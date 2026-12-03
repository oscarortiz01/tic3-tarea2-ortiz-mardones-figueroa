/* Inferencia local B2 en ESP32-S3 a 200 Hz (±8 g), ventana 400 / avance 200 (RF9).
 * Transmite únicamente clase, confianza/margen, tiempo de inferencia y modelo activo.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

typedef void (*b2_send_json_fn_t)(const char *json_line);

esp_err_t b2_infer_start(const char *sid, b2_send_json_fn_t send_fn, const char **err_reason_out);
void b2_infer_request_stop(void);
void b2_infer_stop_and_wait(void);
bool b2_infer_is_active(void);
bool b2_infer_matches_sid(const char *sid);
