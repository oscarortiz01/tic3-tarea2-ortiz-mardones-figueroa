/* Formato binario compacto por modelo (TIC3M1 v1) para inferencia local en ESP32-S3 (RF9/RF10).
 *
 * - Little-endian, arreglos alineados a 8 bytes (apto para lectura directa desde
 *   esp_partition_mmap en flash XIP sin copiar pesos a RAM).
 * - Conserva exactamente el preprocesamiento y los pesos IEEE-754 de la Parte A, sin reentrenar.
 * - Integridad verificada mediante CRC32 sobre todo el payload.
 */
#ifndef TIC3_MODEL_FORMAT_H
#define TIC3_MODEL_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TIC3_BIN_MAGIC        0x314D3354u /* "T3M1" en little-endian */
#define TIC3_BIN_VERSION      1u
#define TIC3_BIN_HEADER_SIZE  64u
#define TIC3_BIN_ALIGN        8u

#define TIC3_FLAG_SVM_MARGIN  (1u << 0)

enum {
    TIC3_N_SAMPLES = 400,
    TIC3_N_AXES    = 3,
    TIC3_N_CLASSES = 5,
    TIC3_N_MODELS  = 6,
    TIC3_N_FEATS   = 35,
};

enum {
    TIC3_MODEL_NAIVE_BAYES   = 0,
    TIC3_MODEL_RANDOM_FOREST = 1,
    TIC3_MODEL_SVM           = 2,
    TIC3_MODEL_CNN_GAF       = 3,
    TIC3_MODEL_LSTM          = 4,
    TIC3_MODEL_CNN_LSTM      = 5,
};

enum {
    TIC3_OK                = 0,
    TIC3_ERR_INPUT         = -1,
    TIC3_ERR_MODEL_ID      = -2,
    TIC3_ERR_FORMAT        = -3,
    TIC3_ERR_CRC           = -4,
    TIC3_ERR_ALIGNMENT     = -5,
    TIC3_ERR_SCRATCH       = -6,
    TIC3_ERR_NOT_LOADED    = -7,
};

typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t model_id;
    uint32_t header_size;
    uint32_t payload_size;
    uint32_t total_size;
    uint32_t payload_crc32;
    uint16_t fs_hz;
    uint16_t range_g;
    uint16_t window_samples;
    uint16_t axes;
    uint16_t classes;
    uint16_t flags;
    uint32_t param0;        /* ML: d (35); LSTM/CNN+LSTM: hidden (16); CNN: 0 */
    uint32_t param1;        /* RF: n_trees; SVM: nsv; otros: 0 */
    uint32_t param2;        /* RF: n_nodes; otros: 0 */
    uint32_t param3;        /* RF: n_leaves; otros: 0 */
    uint32_t scratch_bytes; /* RAM temporal exacta requerida por tic3_single_predict */
    uint32_t reserved[2];
} tic3_bin_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(tic3_bin_header_t) == TIC3_BIN_HEADER_SIZE,
               "tic3_bin_header_t debe medir exactamente 64 bytes");
#endif

static inline size_t tic3_align_up(size_t n, size_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

uint32_t tic3_crc32(const uint8_t *data, size_t len);
const char *tic3_model_name(int model_id);

#ifdef __cplusplus
}
#endif

#endif /* TIC3_MODEL_FORMAT_H */
