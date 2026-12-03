/* Gestión de la partición flash dedicada `model_slot` (un modelo TIC3M1 activo a la vez, RF10). */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"
#include "tic3_single_runtime.h"

#define B2_MODEL_PARTITION_LABEL   "model_slot"
#define B2_MODEL_PARTITION_SUBTYPE 0x40

esp_err_t b2_store_init(void);
size_t b2_store_slot_size(void);
bool b2_store_is_loaded(void);
const tic3_active_model_t *b2_store_active_model(void);
void b2_store_memory_report(tic3_memory_report_t *out);

esp_err_t b2_store_begin_write(uint32_t total_size);
esp_err_t b2_store_write_chunk(const uint8_t *data, size_t len);
esp_err_t b2_store_commit(
    const char *expected_model,
    uint32_t expected_crc32,
    bool has_expected_crc,
    const char **err_reason_out
);
void b2_store_abort(void);
