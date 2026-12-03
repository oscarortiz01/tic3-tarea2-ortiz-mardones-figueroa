/* Inferencia local en tiempo real dentro del ESP32-S3 (RF9):
 * - Core 0 adquiere BMI270 a 200 Hz (±8 g) con la misma política de espera acotada de Parte A.
 * - Core 1 acumula ventanas continuas de 400 muestras (avance 200), se recupera ante cortes,
 *   ejecuta `tic3_single_predict` sobre el modelo activo en flash y envía SOLO el resultado.
 */
#include "b2_local_infer.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#include "acquisition_wait.h"
#include "b2_model_store.h"
#include "bmi270_sensor.h"
#include "capture_config.h"
#include "tic3_single_runtime.h"

#define B2_HZ                200
#define B2_RANGE_G           8
#define B2_PERIOD_US         5000
#define B2_MIN_DT_US         2500
#define B2_MAX_DT_US         7500
#define B2_WINDOW_SAMPLES    400
#define B2_STEP_SAMPLES      200
#define B2_QUEUE_LEN         512
#define B2_GRAVITY_MS2       9.80665f
#define B2_SATURATION_G      7.84f

#define B2_BIT_STOP          BIT0
#define B2_BIT_ACQ_DONE      BIT1
#define B2_BIT_INF_DONE      BIT2

static const char *TAG = "b2_infer";
static const char *CLASS_NAMES[5] = {"caminar", "trotar", "correr", "saltar", "quieto"};

static EventGroupHandle_t s_events = NULL;
static QueueHandle_t s_queue = NULL;
static b2_send_json_fn_t s_send = NULL;
static char s_sid[64];
static volatile bool s_active = false;
static uint8_t *s_scratch = NULL;
static size_t s_scratch_len = 0;
static float *s_ring = NULL;
static float *s_window = NULL;
static int64_t *s_ring_t_us = NULL;
static uint32_t s_predictions = 0;
static uint32_t s_resets = 0;
static uint32_t s_queue_dropped = 0;
static uint32_t s_omitted = 0;

static int64_t b2_now_us(void *ctx) { (void)ctx; return esp_timer_get_time(); }
static bool b2_stopped(void *ctx) {
    (void)ctx;
    return s_events && ((xEventGroupGetBits(s_events) & B2_BIT_STOP) != 0);
}
static capture_read_result_t b2_read_once(void *ctx) {
    esp_err_t r = capture_sensor_read((capture_sample_t *)ctx);
    if (r == ESP_OK) return CAPTURE_READ_OK;
    return (r == ESP_ERR_NOT_FINISHED) ? CAPTURE_READ_AGAIN : CAPTURE_READ_ERROR;
}
static void b2_wait_us(void *ctx, uint32_t us) { (void)ctx; esp_rom_delay_us(us); }

static void b2_acq_task(void *arg) {
    (void)arg;
    const capture_poll_ops_t ops = {
        .now_us = b2_now_us,
        .stopped = b2_stopped,
        .read_once = b2_read_once,
        .wait_us = b2_wait_us,
    };
    int64_t next_us = esp_timer_get_time();
    uint32_t sample_id = 0;

    while ((xEventGroupGetBits(s_events) & B2_BIT_STOP) == 0) {
        int64_t now = esp_timer_get_time();
        if (now < next_us) {
            if (next_us - now > 1500) vTaskDelay(pdMS_TO_TICKS(1));
            else esp_rom_delay_us((uint32_t)(next_us - now));
            continue;
        }
        while (now - next_us >= B2_PERIOD_US) {
            sample_id++;
            s_omitted++;
            next_us += B2_PERIOD_US;
        }
        capture_sample_t s = {.sample_id = sample_id};
        next_us += B2_PERIOD_US;
        capture_poll_stats_t stats;
        capture_poll_result_t res = capture_poll_until(
            &ops, &s, next_us, CAPTURE_READY_RETRY_US, CAPTURE_READY_MAX_RETRIES, &stats
        );
        if (res == CAPTURE_POLL_STOPPED) break;
        sample_id++;
        if (res == CAPTURE_POLL_OK) {
            if (xQueueSend(s_queue, &s, 0) != pdTRUE) {
                s_queue_dropped++;
            }
        } else {
            s_omitted++;
        }
    }
    xEventGroupSetBits(s_events, B2_BIT_ACQ_DONE);
    vTaskDelete(NULL);
}

static void emit_reset_notice(const char *model_name, const char *reason) {
    if (!s_send) return;
    char msg[256];
    snprintf(
        msg, sizeof(msg),
        "{\"status\":\"infer_reset\",\"sid\":\"%s\",\"model\":\"%s\",\"reason\":\"%s\",\"resets\":%" PRIu32 "}\n",
        s_sid, model_name, reason, s_resets
    );
    s_send(msg);
}

static void b2_infer_task(void *arg) {
    (void)arg;
    const tic3_active_model_t *model = b2_store_active_model();
    const char *model_name = model ? tic3_model_name((int)model->header.model_id) : "none";
    int model_id = model ? (int)model->header.model_id : -1;
    bool is_svm = (model_id == TIC3_MODEL_SVM);

    size_t head = 0;
    size_t buffered = 0;
    bool has_emitted_in_run = false;
    size_t since_emit = 0;
    uint32_t window_in_run = 0;
    bool has_prev = false;
    uint32_t last_sid = 0;
    int64_t last_t_us = 0;
    int64_t plot_t[8];
    float plot_x[8], plot_y[8], plot_z[8];
    int plot_n = 0;

    while (1) {
        capture_sample_t s;
        if (xQueueReceive(s_queue, &s, pdMS_TO_TICKS(50)) != pdTRUE) {
            if ((xEventGroupGetBits(s_events) & B2_BIT_ACQ_DONE) != 0 &&
                uxQueueMessagesWaiting(s_queue) == 0) {
                break;
            }
            continue;
        }

        float ax = s.v[0] / B2_GRAVITY_MS2;
        float ay = s.v[1] / B2_GRAVITY_MS2;
        float az = s.v[2] / B2_GRAVITY_MS2;

        /* Vista visual diezmada (25 Hz) para la gráfica ax/ay/az en GUI; la inferencia corre 100% local a 200 Hz. */
        if (s_send && (s.sample_id % 8u == 0u) && isfinite(ax) && isfinite(ay) && isfinite(az)) {
            plot_t[plot_n] = s.t_us;
            plot_x[plot_n] = ax;
            plot_y[plot_n] = ay;
            plot_z[plot_n] = az;
            plot_n++;
            if (plot_n >= 5) {
                char pmsg[384];
                int w = snprintf(pmsg, sizeof(pmsg), "{\"status\":\"infer_plot\",\"sid\":\"%s\",\"samples\":[", s_sid);
                for (int k = 0; k < plot_n && w > 0 && (size_t)w < sizeof(pmsg) - 48; k++) {
                    w += snprintf(
                        pmsg + w, sizeof(pmsg) - (size_t)w,
                        "%s[%" PRId64 ",%.3f,%.3f,%.3f]",
                        k ? "," : "", plot_t[k], plot_x[k], plot_y[k], plot_z[k]
                    );
                }
                if (w > 0 && (size_t)w + 4 < sizeof(pmsg)) {
                    memcpy(pmsg + w, "]}\n", 4);
                    s_send(pmsg);
                }
                plot_n = 0;
            }
        }

        if (!isfinite(ax) || !isfinite(ay) || !isfinite(az)) {
            if (buffered > 0 || has_prev) {
                s_resets++;
                emit_reset_notice(model_name, "valor_no_finito");
            }
            head = buffered = since_emit = 0;
            has_emitted_in_run = has_prev = false;
            window_in_run = 0;
            continue;
        }

        if (fabsf(ax) >= B2_SATURATION_G || fabsf(ay) >= B2_SATURATION_G || fabsf(az) >= B2_SATURATION_G) {
            if (buffered > 0 || has_prev) {
                s_resets++;
                emit_reset_notice(model_name, "saturacion");
            }
            head = buffered = since_emit = 0;
            has_emitted_in_run = has_prev = false;
            window_in_run = 0;
            continue;
        }

        if (has_prev) {
            if (s.sample_id == last_sid) continue;
            int64_t dt_us = s.t_us - last_t_us;
            if (s.sample_id != last_sid + 1u) {
                s_resets++;
                emit_reset_notice(model_name, "salto_sample_id");
                head = buffered = since_emit = 0;
                has_emitted_in_run = false;
                window_in_run = 0;
            } else if (dt_us < B2_MIN_DT_US || dt_us > B2_MAX_DT_US) {
                s_resets++;
                emit_reset_notice(model_name, "pausa_temporal");
                head = buffered = since_emit = 0;
                has_emitted_in_run = false;
                window_in_run = 0;
            }
        }

        s_ring[3 * head + 0] = ax;
        s_ring[3 * head + 1] = ay;
        s_ring[3 * head + 2] = az;
        s_ring_t_us[head] = s.t_us;
        head = (head + 1u) % B2_WINDOW_SAMPLES;
        if (buffered < B2_WINDOW_SAMPLES) buffered++;
        last_sid = s.sample_id;
        last_t_us = s.t_us;
        has_prev = true;

        bool should_predict = false;
        if (!has_emitted_in_run) {
            if (buffered == B2_WINDOW_SAMPLES) {
                has_emitted_in_run = true;
                since_emit = 0;
                should_predict = true;
            }
        } else {
            since_emit++;
            if (since_emit >= B2_STEP_SAMPLES) {
                since_emit = 0;
                should_predict = true;
            }
        }

        if (!should_predict || !model) continue;

        /* Linealiza la ventana continua [head..400) + [0..head) en orden cronológico. */
        size_t first_part = B2_WINDOW_SAMPLES - head;
        memcpy(s_window, s_ring + 3 * head, first_part * 3u * sizeof(float));
        if (head > 0u) {
            memcpy(s_window + first_part * 3u, s_ring, head * 3u * sizeof(float));
        }
        int64_t oldest_t_us = s_ring_t_us[head];
        int64_t newest_t_us = s.t_us;
        int64_t window_span_us = newest_t_us - oldest_t_us;

        double scores[5] = {0};
        double aux[10] = {0};
        int64_t t0 = esp_timer_get_time();
        int pred = tic3_single_predict(model, s_window, s_scratch, s_scratch_len, scores, aux);
        int64_t elapsed_us = esp_timer_get_time() - t0;

        if (pred >= 0 && pred < 5) {
            s_predictions++;
            window_in_run++;
            double top1 = -1e300, top2 = -1e300;
            for (int c = 0; c < 5; c++) {
                if (scores[c] > top1) {
                    top2 = top1;
                    top1 = scores[c];
                } else if (scores[c] > top2) {
                    top2 = scores[c];
                }
            }
            double confidence = scores[pred];
            double margin = top1 - top2;
            uint32_t free_heap = (uint32_t)esp_get_free_heap_size();
            uint32_t min_heap = (uint32_t)esp_get_minimum_free_heap_size();
            uint32_t stack_hwm = (uint32_t)(uxTaskGetStackHighWaterMark(NULL) * sizeof(StackType_t));

            if (s_send) {
                char msg[448];
                snprintf(
                    msg, sizeof(msg),
                    "{\"status\":\"infer_result\",\"sid\":\"%s\",\"model\":\"%s\",\"model_id\":%d,"
                    "\"class_id\":%d,\"label\":\"%s\",\"confidence\":%.6f,\"confidence_type\":\"%s\","
                    "\"margin\":%.6f,\"inference_ms\":%.3f,\"window_in_run\":%" PRIu32 ","
                    "\"resets\":%" PRIu32 ",\"window_span_us\":%" PRId64 ","
                    "\"free_heap_bytes\":%" PRIu32 ",\"min_free_heap_bytes\":%" PRIu32 ","
                    "\"stack_hwm_bytes\":%" PRIu32 "}\n",
                    s_sid, model_name, model_id,
                    pred, CLASS_NAMES[pred], confidence,
                    is_svm ? "margen_ovr" : "probabilidad",
                    margin, (double)elapsed_us / 1000.0, window_in_run,
                    s_resets, window_span_us,
                    free_heap, min_heap, stack_hwm
                );
                s_send(msg);
            }
        }
        vTaskDelay(1);
    }

    if (s_send) {
        char done_msg[320];
        snprintf(
            done_msg, sizeof(done_msg),
            "{\"status\":\"infer_stopped\",\"sid\":\"%s\",\"model\":\"%s\","
            "\"predictions\":%" PRIu32 ",\"resets\":%" PRIu32 ","
            "\"omitted_samples\":%" PRIu32 ",\"queue_dropped\":%" PRIu32 ","
            "\"free_heap_bytes\":%" PRIu32 "}\n",
            s_sid, model_name, s_predictions, s_resets, s_omitted, s_queue_dropped,
            (uint32_t)esp_get_free_heap_size()
        );
        s_send(done_msg);
    }

    xEventGroupSetBits(s_events, B2_BIT_INF_DONE);
    vTaskDelete(NULL);
}

static void release_resources(void) {
    if (s_scratch) { free(s_scratch); s_scratch = NULL; }
    if (s_ring) { free(s_ring); s_ring = NULL; }
    if (s_window) { free(s_window); s_window = NULL; }
    if (s_ring_t_us) { free(s_ring_t_us); s_ring_t_us = NULL; }
    s_scratch_len = 0;
    if (s_queue) { vQueueDelete(s_queue); s_queue = NULL; }
    s_active = false;
}

esp_err_t b2_infer_start(const char *sid, b2_send_json_fn_t send_fn, const char **err_reason_out) {
    if (s_active) {
        if (err_reason_out) *err_reason_out = "session_busy";
        return ESP_ERR_INVALID_STATE;
    }
    const tic3_active_model_t *model = b2_store_active_model();
    if (!model) {
        if (err_reason_out) *err_reason_out = "no_model_loaded";
        return ESP_ERR_INVALID_STATE;
    }
    if (!sid || !sid[0] || strlen(sid) >= sizeof(s_sid)) {
        if (err_reason_out) *err_reason_out = "invalid_sid";
        return ESP_ERR_INVALID_ARG;
    }
    if (capture_sensor_config(B2_HZ, B2_RANGE_G) != ESP_OK) {
        if (err_reason_out) *err_reason_out = "sensor_config_failed";
        return ESP_FAIL;
    }

    if (!s_events) {
        s_events = xEventGroupCreate();
        if (!s_events) {
            if (err_reason_out) *err_reason_out = "no_memory";
            return ESP_ERR_NO_MEM;
        }
    }

    s_scratch_len = model->header.scratch_bytes;
    s_scratch = (uint8_t *)heap_caps_aligned_alloc(8, s_scratch_len, MALLOC_CAP_8BIT);
    s_ring = (float *)heap_caps_malloc(B2_WINDOW_SAMPLES * 3u * sizeof(float), MALLOC_CAP_8BIT);
    s_window = (float *)heap_caps_malloc(B2_WINDOW_SAMPLES * 3u * sizeof(float), MALLOC_CAP_8BIT);
    s_ring_t_us = (int64_t *)heap_caps_malloc(B2_WINDOW_SAMPLES * sizeof(int64_t), MALLOC_CAP_8BIT);
    s_queue = xQueueCreate(B2_QUEUE_LEN, sizeof(capture_sample_t));

    if (!s_scratch || !s_ring || !s_window || !s_ring_t_us || !s_queue) {
        release_resources();
        if (err_reason_out) *err_reason_out = "no_infer_memory";
        return ESP_ERR_NO_MEM;
    }

    strcpy(s_sid, sid);
    s_send = send_fn;
    s_predictions = s_resets = s_queue_dropped = s_omitted = 0;
    xEventGroupClearBits(s_events, B2_BIT_STOP | B2_BIT_ACQ_DONE | B2_BIT_INF_DONE);
    s_active = true;

    tic3_memory_report_t mem;
    b2_store_memory_report(&mem);
    if (s_send) {
        char ack[384];
        snprintf(
            ack, sizeof(ack),
            "{\"status\":\"infer_started\",\"sid\":\"%s\",\"model\":\"%s\",\"model_id\":%d,"
            "\"odr\":%d,\"range\":%d,\"flash_bytes\":%u,\"scratch_ram_bytes\":%u,"
            "\"free_heap_bytes\":%" PRIu32 ",\"min_free_heap_bytes\":%" PRIu32 "}\n",
            s_sid, tic3_model_name((int)model->header.model_id), (int)model->header.model_id,
            B2_HZ, B2_RANGE_G, (unsigned)mem.flash_bytes, (unsigned)mem.scratch_ram_bytes,
            (uint32_t)esp_get_free_heap_size(), (uint32_t)esp_get_minimum_free_heap_size()
        );
        s_send(ack);
    }

    if (xTaskCreatePinnedToCore(b2_infer_task, "b2_infer", 8192, NULL, 5, NULL, 1) != pdPASS) {
        release_resources();
        if (err_reason_out) *err_reason_out = "no_infer_task";
        return ESP_ERR_NO_MEM;
    }
    if (xTaskCreatePinnedToCore(b2_acq_task, "b2_acq", 4096, NULL, 6, NULL, 0) != pdPASS) {
        xEventGroupSetBits(s_events, B2_BIT_STOP | B2_BIT_ACQ_DONE);
        xEventGroupWaitBits(s_events, B2_BIT_INF_DONE, pdFALSE, pdTRUE, portMAX_DELAY);
        release_resources();
        if (err_reason_out) *err_reason_out = "no_acq_task";
        return ESP_ERR_NO_MEM;
    }

    ESP_LOGI(TAG, "Inferencia local B2 iniciada: sid=%s model=%s free_heap=%" PRIu32,
             s_sid, tic3_model_name((int)model->header.model_id), (uint32_t)esp_get_free_heap_size());
    return ESP_OK;
}

void b2_infer_request_stop(void) {
    if (s_active && s_events) {
        xEventGroupSetBits(s_events, B2_BIT_STOP);
    }
}

void b2_infer_stop_and_wait(void) {
    if (!s_active || !s_events) return;
    xEventGroupSetBits(s_events, B2_BIT_STOP);
    xEventGroupWaitBits(s_events, B2_BIT_ACQ_DONE | B2_BIT_INF_DONE, pdFALSE, pdTRUE, portMAX_DELAY);
    release_resources();
}

bool b2_infer_is_active(void) {
    if (s_active && s_events &&
        ((xEventGroupGetBits(s_events) & (B2_BIT_ACQ_DONE | B2_BIT_INF_DONE)) ==
         (B2_BIT_ACQ_DONE | B2_BIT_INF_DONE))) {
        release_resources();
    }
    return s_active;
}

bool b2_infer_matches_sid(const char *sid) {
    return s_active && sid && strcmp(s_sid, sid) == 0;
}
