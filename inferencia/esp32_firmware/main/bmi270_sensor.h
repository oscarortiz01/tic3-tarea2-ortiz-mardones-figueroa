#pragma once
#include <stdint.h>
#include "esp_err.h"
#include "capture_config.h"
typedef struct { uint32_t sample_id; int64_t t_us; float v[6]; } capture_sample_t;
esp_err_t capture_sensor_init(void);
esp_err_t capture_sensor_config(int hz, int range);
esp_err_t capture_sensor_read(capture_sample_t *out);
