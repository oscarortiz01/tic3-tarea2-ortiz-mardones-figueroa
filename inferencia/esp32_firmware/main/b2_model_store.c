/* Almacenamiento y mapeo XIP de un único binario TIC3M1 en la partición flash `model_slot`. */
#include "b2_model_store.h"

#include <inttypes.h>
#include <string.h>
#include "esp_log.h"
#include "esp_partition.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "b2_store";
static const esp_partition_t *s_part = NULL;
static esp_partition_mmap_handle_t s_mmap_handle = 0;
static const void *s_mmap_ptr = NULL;
static tic3_active_model_t s_active_model;
static uint32_t s_write_expected = 0;
static uint32_t s_write_offset = 0;
static bool s_writing = false;

static void unmap_active(void) {
    tic3_single_unload(&s_active_model);
    if (s_mmap_ptr != NULL) {
        esp_partition_munmap(s_mmap_handle);
        s_mmap_ptr = NULL;
        s_mmap_handle = 0;
    }
}

static size_t align_sector(size_t n) {
    return (n + 4095u) & ~4095u;
}

static esp_err_t mount_from_flash(uint32_t total_size, const char **err_reason_out) {
    if (!s_part || total_size < TIC3_BIN_HEADER_SIZE || total_size > s_part->size) {
        if (err_reason_out) *err_reason_out = "model_size_invalid";
        return ESP_ERR_INVALID_SIZE;
    }
    esp_err_t err = esp_partition_mmap(
        s_part,
        0,
        total_size,
        ESP_PARTITION_MMAP_DATA,
        &s_mmap_ptr,
        &s_mmap_handle
    );
    if (err != ESP_OK) {
        if (err_reason_out) *err_reason_out = "flash_mmap_failed";
        return err;
    }

    int rc = tic3_single_load(&s_active_model, (const uint8_t *)s_mmap_ptr, total_size);
    if (rc != TIC3_OK) {
        unmap_active();
        if (err_reason_out) {
            if (rc == TIC3_ERR_CRC) *err_reason_out = "model_crc_mismatch";
            else if (rc == TIC3_ERR_MODEL_ID) *err_reason_out = "model_id_invalid";
            else *err_reason_out = "model_format_invalid";
        }
        return ESP_ERR_INVALID_CRC;
    }
    return ESP_OK;
}

esp_err_t b2_store_init(void) {
    unmap_active();
    s_writing = false;
    s_write_expected = 0;
    s_write_offset = 0;

    s_part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA,
        (esp_partition_subtype_t)B2_MODEL_PARTITION_SUBTYPE,
        B2_MODEL_PARTITION_LABEL
    );
    if (!s_part) {
        ESP_LOGE(TAG, "Partición '%s' no encontrada en tabla de particiones.", B2_MODEL_PARTITION_LABEL);
        return ESP_ERR_NOT_FOUND;
    }

    ESP_LOGI(TAG, "Partición '%s' lista: offset=0x%" PRIx32 ", size=%" PRIu32 " B",
             s_part->label, s_part->address, s_part->size);

    /* Intenta montar automáticamente un modelo íntegro guardado previamente en flash. */
    tic3_bin_header_t hdr;
    if (esp_partition_read(s_part, 0, &hdr, sizeof(hdr)) == ESP_OK &&
        hdr.magic == TIC3_BIN_MAGIC &&
        hdr.version == TIC3_BIN_VERSION &&
        hdr.header_size == TIC3_BIN_HEADER_SIZE &&
        hdr.total_size >= TIC3_BIN_HEADER_SIZE &&
        hdr.total_size <= s_part->size) {
        const char *reason = NULL;
        if (mount_from_flash(hdr.total_size, &reason) == ESP_OK) {
            ESP_LOGI(TAG, "Modelo persistido montado desde flash: %s (%" PRIu32 " B, crc=0x%08" PRIx32 ")",
                     tic3_model_name((int)s_active_model.header.model_id),
                     s_active_model.header.total_size,
                     s_active_model.header.payload_crc32);
        } else {
            ESP_LOGW(TAG, "Contenido previo en '%s' inválido (%s); esperando carga por socket.",
                     s_part->label, reason ? reason : "error");
        }
    }
    return ESP_OK;
}

size_t b2_store_slot_size(void) {
    return s_part ? (size_t)s_part->size : 0u;
}

bool b2_store_is_loaded(void) {
    return s_active_model.loaded != 0;
}

const tic3_active_model_t *b2_store_active_model(void) {
    return s_active_model.loaded ? &s_active_model : NULL;
}

void b2_store_memory_report(tic3_memory_report_t *out) {
    tic3_single_memory_report(&s_active_model, out);
}

esp_err_t b2_store_begin_write(uint32_t total_size) {
    if (!s_part) return ESP_ERR_INVALID_STATE;
    if (total_size < TIC3_BIN_HEADER_SIZE || total_size > s_part->size) {
        return ESP_ERR_INVALID_SIZE;
    }

    unmap_active();
    size_t erase_bytes = align_sector(total_size);
    if (erase_bytes > s_part->size) return ESP_ERR_INVALID_SIZE;

    /* Borra por bloques de 64 KB para ceder CPU al watchdog y Wi-Fi durante cargas grandes. */
    for (size_t off = 0; off < erase_bytes; ) {
        size_t chunk = erase_bytes - off;
        if (chunk > 65536u) chunk = 65536u;
        esp_err_t err = esp_partition_erase_range(s_part, off, chunk);
        if (err != ESP_OK) return err;
        off += chunk;
        vTaskDelay(1);
    }

    s_write_expected = total_size;
    s_write_offset = 0;
    s_writing = true;
    return ESP_OK;
}

esp_err_t b2_store_write_chunk(const uint8_t *data, size_t len) {
    if (!s_writing || !s_part || !data) return ESP_ERR_INVALID_STATE;
    if (len == 0u) return ESP_OK;
    if (s_write_offset + len > s_write_expected) return ESP_ERR_INVALID_SIZE;

    esp_err_t err = esp_partition_write(s_part, s_write_offset, data, len);
    if (err != ESP_OK) {
        b2_store_abort();
        return err;
    }
    s_write_offset += (uint32_t)len;
    return ESP_OK;
}

void b2_store_abort(void) {
    unmap_active();
    s_writing = false;
    s_write_expected = 0;
    s_write_offset = 0;
    if (s_part) {
        /* Invalida el primer sector para que nunca quede un binario parcial montable. */
        esp_partition_erase_range(s_part, 0, 4096u);
    }
}

esp_err_t b2_store_commit(
    const char *expected_model,
    uint32_t expected_crc32,
    bool has_expected_crc,
    const char **err_reason_out
) {
    if (!s_writing || !s_part) {
        if (err_reason_out) *err_reason_out = "not_writing";
        return ESP_ERR_INVALID_STATE;
    }
    uint32_t total = s_write_expected;
    uint32_t written = s_write_offset;
    s_writing = false;

    if (written != total) {
        b2_store_abort();
        if (err_reason_out) *err_reason_out = "model_size_mismatch";
        return ESP_ERR_INVALID_SIZE;
    }

    esp_err_t err = mount_from_flash(total, err_reason_out);
    if (err != ESP_OK) {
        b2_store_abort();
        return err;
    }

    const char *actual_name = tic3_model_name((int)s_active_model.header.model_id);
    if (expected_model && expected_model[0] && strcmp(actual_name, expected_model) != 0) {
        b2_store_abort();
        if (err_reason_out) *err_reason_out = "model_name_mismatch";
        return ESP_ERR_INVALID_ARG;
    }
    if (has_expected_crc && s_active_model.header.payload_crc32 != expected_crc32) {
        b2_store_abort();
        if (err_reason_out) *err_reason_out = "model_crc_mismatch";
        return ESP_ERR_INVALID_CRC;
    }

    ESP_LOGI(TAG, "Modelo cargado y verificado en flash: %s (%" PRIu32 " B, scratch=%" PRIu32 " B, crc=0x%08" PRIx32 ")",
             actual_name,
             s_active_model.header.total_size,
             s_active_model.header.scratch_bytes,
             s_active_model.header.payload_crc32);
    return ESP_OK;
}
