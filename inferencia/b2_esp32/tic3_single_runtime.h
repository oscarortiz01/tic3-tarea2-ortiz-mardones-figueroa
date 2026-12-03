/* Runtime C11 de modelo único (sin pesos compilados en duro, sin VLAs en pila).
 * Carga exactamente un binario TIC3M1 a la vez desde un buffer o partición mapeada.
 */
#ifndef TIC3_SINGLE_RUNTIME_H
#define TIC3_SINGLE_RUNTIME_H

#include <stddef.h>
#include <stdint.h>
#include "tic3_model_format.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t d;
    const int32_t *indices;
    const double *mean;
    const double *scale;
} tic3_ml_prep_t;

typedef struct {
    tic3_ml_prep_t prep;
    const double *theta;
    const double *var;
    const double *prior;
} tic3_nb_view_t;

typedef struct {
    tic3_ml_prep_t prep;
    int32_t trees;
    int32_t nodes;
    int32_t leaves;
    const int32_t *roots;
    const int32_t *left;
    const int32_t *right;
    const int32_t *feature;
    const double *threshold;
    const double *leaf_values;
} tic3_rf_view_t;

typedef struct {
    tic3_ml_prep_t prep;
    int32_t nsv;
    const int32_t *n_support;
    double gamma;
    const double *intercept;
    const double *sv;
    const double *dual;
} tic3_svm_view_t;

typedef struct {
    const float *gaf_min;
    const float *gaf_max;
    const float *c1w;
    const float *c1b;
    const float *c2w;
    const float *c2b;
    const float *embw;
    const float *embb;
    const float *outw;
    const float *outb;
} tic3_cnn_view_t;

typedef struct {
    int32_t hidden;
    const double *mean;
    const double *scale;
    const float *wi;
    const float *wh;
    const float *bi;
    const float *bh;
    const float *projw;
    const float *projb;
    const float *outw;
    const float *outb;
} tic3_lstm_view_t;

typedef struct {
    tic3_cnn_view_t cnn;
    tic3_lstm_view_t seq;
    const float *fus_w1;
    const float *fus_b1;
    const float *fus_w2;
    const float *fus_b2;
} tic3_fusion_view_t;

typedef struct {
    int loaded;
    tic3_bin_header_t header;
    union {
        tic3_nb_view_t nb;
        tic3_rf_view_t rf;
        tic3_svm_view_t svm;
        tic3_cnn_view_t cnn;
        tic3_lstm_view_t lstm;
        tic3_fusion_view_t fusion;
    } view;
} tic3_active_model_t;

typedef struct {
    size_t flash_bytes;
    size_t descriptor_ram_bytes;
    size_t scratch_ram_bytes;
    size_t input_window_bytes;
    size_t total_runtime_ram_bytes;
} tic3_memory_report_t;

size_t tic3_required_scratch_bytes(int model_id, uint32_t param0, uint32_t param1);

int tic3_single_load(tic3_active_model_t *model, const uint8_t *buf, size_t len);
void tic3_single_unload(tic3_active_model_t *model);

int tic3_single_predict(
    const tic3_active_model_t *model,
    const float *raw1200,
    uint8_t *scratch,
    size_t scratch_len,
    double *scores5,
    double *aux10
);

void tic3_single_memory_report(const tic3_active_model_t *model, tic3_memory_report_t *out);

/* Utilidades de verificación de preprocesamiento (misma firma semántica que Parte A). */
void tic3_single_features(const float *raw1200, uint8_t *scratch, size_t scratch_len, double *features35);
int tic3_single_scaled(const tic3_active_model_t *model, const float *raw1200, uint8_t *scratch, size_t scratch_len, double *scaled);
int tic3_single_gaf(const tic3_active_model_t *model, const float *raw1200, float *image3072);
int tic3_single_sequence(const tic3_active_model_t *model, const float *raw1200, float *sequence1200);

#ifdef __cplusplus
}
#endif

#endif /* TIC3_SINGLE_RUNTIME_H */
