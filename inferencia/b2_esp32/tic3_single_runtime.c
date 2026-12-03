/* Runtime C11 puro + libm para ejecutar un único modelo TIC3M1 desde memoria o flash XIP.
 *
 * Decisiones clave para ESP32-S3:
 * - Cero copias de pesos a RAM: todos los punteros apuntan directamente al buffer binario.
 * - Cero VLAs en la pila: todo buffer temporal vive en `scratch` (alineado a 8 bytes).
 * - Conserva exactamente el preprocesamiento de Parte A (FFT400, 35 features, GASF 3x32x32,
 *   z-score de secuencia 400x3, OvO SVM y corte |eje| >= 7.84 g).
 */
#include "tic3_single_runtime.h"

#include <math.h>
#include <string.h>

#define TIC3_PI 3.14159265358979323846264338327950288
#define TIC3_SATURATION_G 7.84

typedef struct {
    double re;
    double im;
} tic3_complex_t;

/* -------------------- CRC32 y utilidades de formato -------------------- */

uint32_t tic3_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

const char *tic3_model_name(int model_id) {
    switch (model_id) {
        case TIC3_MODEL_NAIVE_BAYES:   return "naive_bayes";
        case TIC3_MODEL_RANDOM_FOREST: return "random_forest";
        case TIC3_MODEL_SVM:           return "svm";
        case TIC3_MODEL_CNN_GAF:       return "cnn_gaf";
        case TIC3_MODEL_LSTM:          return "lstm";
        case TIC3_MODEL_CNN_LSTM:      return "cnn_lstm";
        default:                       return "unknown";
    }
}

/* -------------------- Dimensionamiento exacto de scratch RAM -------------------- */

static size_t ml_fft_scratch_bytes(void) {
    /* sig[400] (3200 B) + spectrum[400] (6400 B) + fft_tmp[400] (6400 B) */
    size_t off = 0;
    off += tic3_align_up(400u * sizeof(double), TIC3_BIN_ALIGN);
    off += tic3_align_up(400u * sizeof(tic3_complex_t), TIC3_BIN_ALIGN);
    off += tic3_align_up(400u * sizeof(tic3_complex_t), TIC3_BIN_ALIGN);
    return off;
}

static size_t cnn_scratch_bytes(void) {
    /* image[3*32*32] (12288 B) + buf_a[8*32*32] (32768 B) + buf_b[8*16*16] (8192 B) */
    size_t off = 0;
    off += tic3_align_up(3072u * sizeof(float), TIC3_BIN_ALIGN);
    off += tic3_align_up(8192u * sizeof(float), TIC3_BIN_ALIGN);
    off += tic3_align_up(2048u * sizeof(float), TIC3_BIN_ALIGN);
    return off;
}

static size_t lstm_scratch_bytes(void) {
    /* sequence[400*3] (4800 B) */
    return tic3_align_up(1200u * sizeof(float), TIC3_BIN_ALIGN);
}

size_t tic3_required_scratch_bytes(int model_id, uint32_t param0, uint32_t param1) {
    (void)param0;
    switch (model_id) {
        case TIC3_MODEL_NAIVE_BAYES:
        case TIC3_MODEL_RANDOM_FOREST:
            return ml_fft_scratch_bytes();
        case TIC3_MODEL_SVM: {
            size_t fft_sz = ml_fft_scratch_bytes();
            size_t kern_sz = tic3_align_up((size_t)param1 * sizeof(double), TIC3_BIN_ALIGN);
            return fft_sz > kern_sz ? fft_sz : kern_sz;
        }
        case TIC3_MODEL_CNN_GAF:
            return cnn_scratch_bytes();
        case TIC3_MODEL_LSTM:
            return lstm_scratch_bytes();
        case TIC3_MODEL_CNN_LSTM: {
            size_t c = cnn_scratch_bytes();
            size_t l = lstm_scratch_bytes();
            return c > l ? c : l;
        }
        default:
            return 0u;
    }
}

/* -------------------- Lector seguro con verificación de límites -------------------- */

typedef struct {
    const uint8_t *base;
    size_t offset;
    size_t limit;
} bin_cursor_t;

static const void *take_array(bin_cursor_t *cur, size_t count, size_t elem_size) {
    size_t start = tic3_align_up(cur->offset, TIC3_BIN_ALIGN);
    if (elem_size != 0u && count > (SIZE_MAX - start) / elem_size) {
        return NULL;
    }
    size_t bytes = count * elem_size;
    if (start > cur->limit || bytes > cur->limit - start) {
        return NULL;
    }
    const void *ptr = (const void *)(cur->base + start);
    cur->offset = tic3_align_up(start + bytes, TIC3_BIN_ALIGN);
    return ptr;
}

static int read_ml_prep(bin_cursor_t *cur, int32_t d, tic3_ml_prep_t *prep) {
    if (d <= 0 || d > TIC3_N_FEATS) return TIC3_ERR_FORMAT;
    prep->d = d;
    prep->indices = (const int32_t *)take_array(cur, (size_t)d, sizeof(int32_t));
    prep->mean    = (const double *)take_array(cur, (size_t)d, sizeof(double));
    prep->scale   = (const double *)take_array(cur, (size_t)d, sizeof(double));
    if (!prep->indices || !prep->mean || !prep->scale) return TIC3_ERR_FORMAT;
    for (int32_t i = 0; i < d; i++) {
        if (prep->indices[i] < 0 || prep->indices[i] >= TIC3_N_FEATS) return TIC3_ERR_FORMAT;
        if (!isfinite(prep->mean[i]) || !isfinite(prep->scale[i]) || prep->scale[i] <= 0.0) {
            return TIC3_ERR_FORMAT;
        }
    }
    return TIC3_OK;
}

static int read_cnn_branch(bin_cursor_t *cur, int with_output, tic3_cnn_view_t *cnn) {
    cnn->gaf_min = (const float *)take_array(cur, 3u, sizeof(float));
    cnn->gaf_max = (const float *)take_array(cur, 3u, sizeof(float));
    cnn->c1w     = (const float *)take_array(cur, 8u * 3u * 3u * 3u, sizeof(float));
    cnn->c1b     = (const float *)take_array(cur, 8u, sizeof(float));
    cnn->c2w     = (const float *)take_array(cur, 16u * 8u * 3u * 3u, sizeof(float));
    cnn->c2b     = (const float *)take_array(cur, 16u, sizeof(float));
    cnn->embw    = (const float *)take_array(cur, 32u * 1024u, sizeof(float));
    cnn->embb    = (const float *)take_array(cur, 32u, sizeof(float));
    if (!cnn->gaf_min || !cnn->gaf_max || !cnn->c1w || !cnn->c1b ||
        !cnn->c2w || !cnn->c2b || !cnn->embw || !cnn->embb) {
        return TIC3_ERR_FORMAT;
    }
    if (with_output) {
        cnn->outw = (const float *)take_array(cur, 5u * 32u, sizeof(float));
        cnn->outb = (const float *)take_array(cur, 5u, sizeof(float));
        if (!cnn->outw || !cnn->outb) return TIC3_ERR_FORMAT;
    } else {
        cnn->outw = NULL;
        cnn->outb = NULL;
    }
    return TIC3_OK;
}

static int read_lstm_branch(bin_cursor_t *cur, int32_t hidden, int with_output, tic3_lstm_view_t *seq) {
    if (hidden != 16 && hidden != 32) return TIC3_ERR_FORMAT;
    size_t h = (size_t)hidden;
    seq->hidden = hidden;
    seq->mean   = (const double *)take_array(cur, 3u, sizeof(double));
    seq->scale  = (const double *)take_array(cur, 3u, sizeof(double));
    seq->wi     = (const float *)take_array(cur, 4u * h * 3u, sizeof(float));
    seq->wh     = (const float *)take_array(cur, 4u * h * h, sizeof(float));
    seq->bi     = (const float *)take_array(cur, 4u * h, sizeof(float));
    seq->bh     = (const float *)take_array(cur, 4u * h, sizeof(float));
    seq->projw  = (const float *)take_array(cur, 16u * h, sizeof(float));
    seq->projb  = (const float *)take_array(cur, 16u, sizeof(float));
    if (!seq->mean || !seq->scale || !seq->wi || !seq->wh ||
        !seq->bi || !seq->bh || !seq->projw || !seq->projb) {
        return TIC3_ERR_FORMAT;
    }
    if (with_output) {
        seq->outw = (const float *)take_array(cur, 5u * 16u, sizeof(float));
        seq->outb = (const float *)take_array(cur, 5u, sizeof(float));
        if (!seq->outw || !seq->outb) return TIC3_ERR_FORMAT;
    } else {
        seq->outw = NULL;
        seq->outb = NULL;
    }
    return TIC3_OK;
}

void tic3_single_unload(tic3_active_model_t *model) {
    if (model) {
        memset(model, 0, sizeof(*model));
    }
}

int tic3_single_load(tic3_active_model_t *model, const uint8_t *buf, size_t len) {
    if (!model || !buf) return TIC3_ERR_FORMAT;
    tic3_single_unload(model);

    if (((uintptr_t)buf % TIC3_BIN_ALIGN) != 0u) {
        return TIC3_ERR_ALIGNMENT;
    }
    if (len < TIC3_BIN_HEADER_SIZE) {
        return TIC3_ERR_FORMAT;
    }

    tic3_bin_header_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != TIC3_BIN_MAGIC || hdr.version != TIC3_BIN_VERSION ||
        hdr.header_size != TIC3_BIN_HEADER_SIZE) {
        return TIC3_ERR_FORMAT;
    }
    if (hdr.model_id >= TIC3_N_MODELS) {
        return TIC3_ERR_MODEL_ID;
    }
    if (hdr.fs_hz != 200u || hdr.range_g != 8u || hdr.window_samples != TIC3_N_SAMPLES ||
        hdr.axes != TIC3_N_AXES || hdr.classes != TIC3_N_CLASSES) {
        return TIC3_ERR_FORMAT;
    }
    if (hdr.total_size != hdr.header_size + hdr.payload_size || hdr.total_size > len) {
        return TIC3_ERR_FORMAT;
    }

    const uint8_t *payload = buf + hdr.header_size;
    uint32_t crc = tic3_crc32(payload, hdr.payload_size);
    if (crc != hdr.payload_crc32) {
        return TIC3_ERR_CRC;
    }

    size_t req_scratch = tic3_required_scratch_bytes((int)hdr.model_id, hdr.param0, hdr.param1);
    if (hdr.scratch_bytes < req_scratch) {
        return TIC3_ERR_FORMAT;
    }

    bin_cursor_t cur = { payload, 0u, hdr.payload_size };
    int rc = TIC3_OK;

    switch (hdr.model_id) {
        case TIC3_MODEL_NAIVE_BAYES: {
            tic3_nb_view_t *nb = &model->view.nb;
            rc = read_ml_prep(&cur, (int32_t)hdr.param0, &nb->prep);
            if (rc != TIC3_OK) return rc;
            size_t d = (size_t)nb->prep.d;
            nb->theta = (const double *)take_array(&cur, 5u * d, sizeof(double));
            nb->var   = (const double *)take_array(&cur, 5u * d, sizeof(double));
            nb->prior = (const double *)take_array(&cur, 5u, sizeof(double));
            if (!nb->theta || !nb->var || !nb->prior) return TIC3_ERR_FORMAT;
            break;
        }
        case TIC3_MODEL_RANDOM_FOREST: {
            tic3_rf_view_t *rf = &model->view.rf;
            rc = read_ml_prep(&cur, (int32_t)hdr.param0, &rf->prep);
            if (rc != TIC3_OK) return rc;
            rf->trees  = (int32_t)hdr.param1;
            rf->nodes  = (int32_t)hdr.param2;
            rf->leaves = (int32_t)hdr.param3;
            if (rf->trees <= 0 || rf->nodes <= 0 || rf->leaves <= 0) return TIC3_ERR_FORMAT;
            rf->roots       = (const int32_t *)take_array(&cur, (size_t)rf->trees, sizeof(int32_t));
            rf->left        = (const int32_t *)take_array(&cur, (size_t)rf->nodes, sizeof(int32_t));
            rf->right       = (const int32_t *)take_array(&cur, (size_t)rf->nodes, sizeof(int32_t));
            rf->feature     = (const int32_t *)take_array(&cur, (size_t)rf->nodes, sizeof(int32_t));
            rf->threshold   = (const double *)take_array(&cur, (size_t)rf->nodes, sizeof(double));
            rf->leaf_values = (const double *)take_array(&cur, (size_t)rf->leaves * 5u, sizeof(double));
            if (!rf->roots || !rf->left || !rf->right || !rf->feature ||
                !rf->threshold || !rf->leaf_values) {
                return TIC3_ERR_FORMAT;
            }
            for (int32_t t = 0; t < rf->trees; t++) {
                if (rf->roots[t] < 0 || rf->roots[t] >= rf->nodes) return TIC3_ERR_FORMAT;
            }
            for (int32_t n = 0; n < rf->nodes; n++) {
                if (rf->left[n] >= 0) {
                    if (rf->left[n] >= rf->nodes || rf->right[n] < 0 || rf->right[n] >= rf->nodes ||
                        rf->feature[n] < 0 || rf->feature[n] >= rf->prep.d) {
                        return TIC3_ERR_FORMAT;
                    }
                } else {
                    int32_t leaf = -(rf->left[n] + 1);
                    if (leaf < 0 || leaf >= rf->leaves) return TIC3_ERR_FORMAT;
                }
            }
            break;
        }
        case TIC3_MODEL_SVM: {
            tic3_svm_view_t *svm = &model->view.svm;
            rc = read_ml_prep(&cur, (int32_t)hdr.param0, &svm->prep);
            if (rc != TIC3_OK) return rc;
            svm->nsv = (int32_t)hdr.param1;
            if (svm->nsv <= 0) return TIC3_ERR_FORMAT;
            svm->n_support = (const int32_t *)take_array(&cur, 5u, sizeof(int32_t));
            const double *gamma_ptr = (const double *)take_array(&cur, 1u, sizeof(double));
            svm->intercept = (const double *)take_array(&cur, 10u, sizeof(double));
            svm->sv        = (const double *)take_array(&cur, (size_t)svm->nsv * (size_t)svm->prep.d, sizeof(double));
            svm->dual      = (const double *)take_array(&cur, 4u * (size_t)svm->nsv, sizeof(double));
            if (!svm->n_support || !gamma_ptr || !svm->intercept || !svm->sv || !svm->dual) {
                return TIC3_ERR_FORMAT;
            }
            svm->gamma = *gamma_ptr;
            int32_t sum_sv = 0;
            for (int i = 0; i < 5; i++) {
                if (svm->n_support[i] < 0) return TIC3_ERR_FORMAT;
                sum_sv += svm->n_support[i];
            }
            if (sum_sv != svm->nsv) return TIC3_ERR_FORMAT;
            break;
        }
        case TIC3_MODEL_CNN_GAF: {
            rc = read_cnn_branch(&cur, 1, &model->view.cnn);
            if (rc != TIC3_OK) return rc;
            break;
        }
        case TIC3_MODEL_LSTM: {
            rc = read_lstm_branch(&cur, (int32_t)hdr.param0, 1, &model->view.lstm);
            if (rc != TIC3_OK) return rc;
            break;
        }
        case TIC3_MODEL_CNN_LSTM: {
            tic3_fusion_view_t *fus = &model->view.fusion;
            rc = read_cnn_branch(&cur, 0, &fus->cnn);
            if (rc != TIC3_OK) return rc;
            rc = read_lstm_branch(&cur, (int32_t)hdr.param0, 0, &fus->seq);
            if (rc != TIC3_OK) return rc;
            fus->fus_w1 = (const float *)take_array(&cur, 16u * 48u, sizeof(float));
            fus->fus_b1 = (const float *)take_array(&cur, 16u, sizeof(float));
            fus->fus_w2 = (const float *)take_array(&cur, 5u * 16u, sizeof(float));
            fus->fus_b2 = (const float *)take_array(&cur, 5u, sizeof(float));
            if (!fus->fus_w1 || !fus->fus_b1 || !fus->fus_w2 || !fus->fus_b2) {
                return TIC3_ERR_FORMAT;
            }
            break;
        }
        default:
            return TIC3_ERR_MODEL_ID;
    }

    if (cur.offset != hdr.payload_size) {
        return TIC3_ERR_FORMAT;
    }

    model->header = hdr;
    model->loaded = 1;
    return TIC3_OK;
}

void tic3_single_memory_report(const tic3_active_model_t *model, tic3_memory_report_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!model || !model->loaded) return;
    out->flash_bytes = model->header.total_size;
    out->descriptor_ram_bytes = sizeof(tic3_active_model_t);
    out->scratch_ram_bytes = model->header.scratch_bytes;
    out->input_window_bytes = (size_t)TIC3_N_SAMPLES * (size_t)TIC3_N_AXES * sizeof(float);
    out->total_runtime_ram_bytes =
        out->descriptor_ram_bytes + out->scratch_ram_bytes + out->input_window_bytes;
}

/* -------------------- FFT400 sin VLA (usa buffer temporal `tmp`) -------------------- */

static void fft_real_ws(
    tic3_complex_t *out,
    tic3_complex_t *tmp,
    const double *in,
    int stride,
    int n
) {
    if (n == 1) {
        out[0].re = in[0];
        out[0].im = 0.0;
        return;
    }
    int p = (n % 2 == 0) ? 2 : 5;
    int m = n / p;
    for (int j = 0; j < p; j++) {
        fft_real_ws(out + j * m, tmp + j * m, in + j * stride, stride * p, m);
    }
    for (int k = 0; k < n; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < p; j++) {
            double a = -2.0 * TIC3_PI * (double)j * (double)k / (double)n;
            double c = cos(a), s = sin(a);
            tic3_complex_t z = out[j * m + (k % m)];
            re += z.re * c - z.im * s;
            im += z.re * s + z.im * c;
        }
        tmp[k].re = re;
        tmp[k].im = im;
    }
    memcpy(out, tmp, (size_t)n * sizeof(tic3_complex_t));
}

void tic3_single_features(const float *raw, uint8_t *scratch, size_t scratch_len, double *f) {
    if (!raw || !scratch || !f || scratch_len < ml_fft_scratch_bytes()) return;

    double *sig = (double *)scratch;
    tic3_complex_t *spectrum = (tic3_complex_t *)(scratch + tic3_align_up(400u * sizeof(double), TIC3_BIN_ALIGN));
    tic3_complex_t *fft_tmp  = (tic3_complex_t *)((uint8_t *)spectrum + tic3_align_up(400u * sizeof(tic3_complex_t), TIC3_BIN_ALIGN));

    double means[4];
    for (int c = 0; c < 4; c++) {
        double sum = 0.0, sq = 0.0, lo = 0.0, hi = 0.0;
        for (int t = 0; t < 400; t++) {
            double v;
            if (c < 3) {
                v = (double)raw[3 * t + c];
            } else {
                double x = (double)raw[3 * t + 0];
                double y = (double)raw[3 * t + 1];
                double z = (double)raw[3 * t + 2];
                v = sqrt(x * x + y * y + z * z);
            }
            sig[t] = v;
            if (t == 0) {
                lo = hi = v;
            } else {
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            sum += v;
            sq += v * v;
        }
        double mean = sum / 400.0;
        double var = 0.0;
        means[c] = mean;
        for (int t = 0; t < 400; t++) {
            sig[t] -= mean;
            var += sig[t] * sig[t];
        }
        fft_real_ws(spectrum, fft_tmp, sig, 1, 400);
        double energy = 0.0, peak = -1.0;
        int peak_k = 0;
        for (int k = 1; k <= 200; k++) {
            double power = spectrum[k].re * spectrum[k].re + spectrum[k].im * spectrum[k].im;
            energy += power;
            if (power > peak) {
                peak = power;
                peak_k = k;
            }
        }
        double *z = f + 8 * c;
        z[0] = mean;
        z[1] = sqrt(var / 400.0);
        z[2] = lo;
        z[3] = hi;
        z[4] = hi - lo;
        z[5] = sqrt(sq / 400.0);
        z[6] = energy > 1e-20 ? (double)peak_k * 0.5 : 0.0;
        z[7] = energy / 400.0;
    }

    const int pairs[3][2] = { {0, 1}, {0, 2}, {1, 2} };
    for (int k = 0; k < 3; k++) {
        int i = pairs[k][0], j = pairs[k][1];
        double num = 0.0, vi = 0.0, vj = 0.0;
        for (int t = 0; t < 400; t++) {
            double u = (double)raw[3 * t + i] - means[i];
            double v = (double)raw[3 * t + j] - means[j];
            num += u * v;
            vi += u * u;
            vj += v * v;
        }
        double den = sqrt(vi * vj);
        double q = den > 0.0 ? num / den : 0.0;
        f[32 + k] = fmax(-1.0, fmin(1.0, q));
    }
}

static const tic3_ml_prep_t *get_ml_prep(const tic3_active_model_t *m) {
    if (!m || !m->loaded) return NULL;
    switch (m->header.model_id) {
        case TIC3_MODEL_NAIVE_BAYES:   return &m->view.nb.prep;
        case TIC3_MODEL_RANDOM_FOREST: return &m->view.rf.prep;
        case TIC3_MODEL_SVM:           return &m->view.svm.prep;
        default:                       return NULL;
    }
}

int tic3_single_scaled(
    const tic3_active_model_t *model,
    const float *raw,
    uint8_t *scratch,
    size_t scratch_len,
    double *out
) {
    const tic3_ml_prep_t *p = get_ml_prep(model);
    if (!p || !raw || !scratch || !out || scratch_len < ml_fft_scratch_bytes()) {
        return TIC3_ERR_NOT_LOADED;
    }
    double f[TIC3_N_FEATS];
    tic3_single_features(raw, scratch, scratch_len, f);
    for (int32_t i = 0; i < p->d; i++) {
        out[i] = (f[p->indices[i]] - p->mean[i]) / p->scale[i];
    }
    return (int)p->d;
}

/* -------------------- Preprocesamiento DL (GASF y secuencia) -------------------- */

static void compute_gaf(const float *minimum, const float *maximum, const float *raw, float *out) {
    for (int c = 0; c < 3; c++) {
        float u[32], s[32];
        int start = 0;
        float width = maximum[c] - minimum[c];
        for (int k = 0; k < 32; k++) {
            int n = (k < 16) ? 13 : 12;
            float sum = 0.0f;
            for (int i = 0; i < n; i++) sum += raw[3 * (start + i) + c];
            start += n;
            float v = (width <= 1e-8f) ? 0.5f : (sum / (float)n - minimum[c]) / width;
            u[k] = fmaxf(0.0f, fminf(1.0f, v));
            s[k] = sqrtf(fmaxf(0.0f, 1.0f - u[k] * u[k]));
        }
        for (int i = 0; i < 32; i++) {
            for (int j = 0; j < 32; j++) {
                out[c * 1024 + i * 32 + j] = u[i] * u[j] - s[i] * s[j];
            }
        }
    }
}

int tic3_single_gaf(const tic3_active_model_t *model, const float *raw, float *image) {
    if (!model || !model->loaded || !raw || !image) return TIC3_ERR_NOT_LOADED;
    if (model->header.model_id == TIC3_MODEL_CNN_GAF) {
        compute_gaf(model->view.cnn.gaf_min, model->view.cnn.gaf_max, raw, image);
        return TIC3_OK;
    }
    if (model->header.model_id == TIC3_MODEL_CNN_LSTM) {
        compute_gaf(model->view.fusion.cnn.gaf_min, model->view.fusion.cnn.gaf_max, raw, image);
        return TIC3_OK;
    }
    return TIC3_ERR_MODEL_ID;
}

static void compute_sequence(const double *mean, const double *scale, const float *raw, float *out) {
    for (int t = 0; t < 400; t++) {
        for (int c = 0; c < 3; c++) {
            out[3 * t + c] = (float)(((double)raw[3 * t + c] - mean[c]) / scale[c]);
        }
    }
}

int tic3_single_sequence(const tic3_active_model_t *model, const float *raw, float *sequence) {
    if (!model || !model->loaded || !raw || !sequence) return TIC3_ERR_NOT_LOADED;
    if (model->header.model_id == TIC3_MODEL_LSTM) {
        compute_sequence(model->view.lstm.mean, model->view.lstm.scale, raw, sequence);
        return TIC3_OK;
    }
    if (model->header.model_id == TIC3_MODEL_CNN_LSTM) {
        compute_sequence(model->view.fusion.seq.mean, model->view.fusion.seq.scale, raw, sequence);
        return TIC3_OK;
    }
    return TIC3_ERR_MODEL_ID;
}

/* -------------------- Capas DL (acumulación double -> salida float32) -------------------- */

static void dense_layer(
    const float *in,
    const float *w,
    const float *b,
    int ni,
    int no,
    float *out,
    int relu
) {
    for (int o = 0; o < no; o++) {
        double sum = 0.0;
        const float *row = w + o * ni;
        for (int i = 0; i < ni; i++) sum += (double)row[i] * (double)in[i];
        float v = (float)(sum + (double)b[o]);
        out[o] = relu ? fmaxf(0.0f, v) : v;
    }
}

static void conv3x3_relu(
    const float *in,
    const float *w,
    const float *b,
    int ci,
    int co,
    int n,
    float *out
) {
    for (int o = 0; o < co; o++) {
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                double sum = 0.0;
                for (int c = 0; c < ci; c++) {
                    for (int ky = 0; ky < 3; ky++) {
                        int yy = y + ky - 1;
                        if (yy < 0 || yy >= n) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int xx = x + kx - 1;
                            if (xx < 0 || xx >= n) continue;
                            sum += (double)in[(c * n + yy) * n + xx] *
                                   (double)w[((o * ci + c) * 3 + ky) * 3 + kx];
                        }
                    }
                }
                out[(o * n + y) * n + x] = fmaxf(0.0f, (float)(sum + (double)b[o]));
            }
        }
    }
}

static void maxpool2x2(const float *in, int channels, int n, float *out) {
    int m = n / 2;
    for (int c = 0; c < channels; c++) {
        for (int y = 0; y < m; y++) {
            for (int x = 0; x < m; x++) {
                float v = in[(c * n + 2 * y) * n + 2 * x];
                for (int dy = 0; dy < 2; dy++) {
                    for (int dx = 0; dx < 2; dx++) {
                        float cand = in[(c * n + 2 * y + dy) * n + 2 * x + dx];
                        if (cand > v) v = cand;
                    }
                }
                out[(c * m + y) * m + x] = v;
            }
        }
    }
}

static void cnn_embedding_ws(
    const tic3_cnn_view_t *p,
    const float *raw,
    uint8_t *scratch,
    float *embedding32
) {
    float *image = (float *)scratch;
    float *buf_a = (float *)(scratch + tic3_align_up(3072u * sizeof(float), TIC3_BIN_ALIGN));
    float *buf_b = (float *)((uint8_t *)buf_a + tic3_align_up(8192u * sizeof(float), TIC3_BIN_ALIGN));

    compute_gaf(p->gaf_min, p->gaf_max, raw, image);
    conv3x3_relu(image, p->c1w, p->c1b, 3, 8, 32, buf_a);  /* 8x32x32 -> buf_a (32 KB) */
    maxpool2x2(buf_a, 8, 32, buf_b);                       /* 8x16x16 -> buf_b (8 KB)  */
    conv3x3_relu(buf_b, p->c2w, p->c2b, 8, 16, 16, buf_a); /* 16x16x16 -> buf_a (16 KB)*/
    maxpool2x2(buf_a, 16, 16, buf_b);                      /* 16x8x8 -> buf_b (4 KB)   */
    dense_layer(buf_b, p->embw, p->embb, 1024, 32, embedding32, 1);
}

static float sigmoidf_fast(float a) {
    return 1.0f / (1.0f + expf(-a));
}

static void lstm_embedding_ws(
    const tic3_lstm_view_t *p,
    const float *raw,
    uint8_t *scratch,
    float *embedding16
) {
    float *sequence = (float *)scratch;
    compute_sequence(p->mean, p->scale, raw, sequence);

    int n = (int)p->hidden;
    float h[32] = {0};
    float c[32] = {0};
    float g[128];

    for (int t = 0; t < 400; t++) {
        const float *xt = sequence + 3 * t;
        for (int row = 0; row < 4 * n; row++) {
            double ih = 0.0, hh = 0.0;
            const float *wi_row = p->wi + row * 3;
            const float *wh_row = p->wh + row * n;
            for (int i = 0; i < 3; i++) ih += (double)wi_row[i] * (double)xt[i];
            for (int i = 0; i < n; i++) hh += (double)wh_row[i] * (double)h[i];
            g[row] = (float)(ih + (double)p->bi[row] + hh + (double)p->bh[row]);
        }
        for (int i = 0; i < n; i++) {
            c[i] = sigmoidf_fast(g[n + i]) * c[i] + sigmoidf_fast(g[i]) * tanhf(g[2 * n + i]);
            h[i] = sigmoidf_fast(g[3 * n + i]) * tanhf(c[i]);
        }
    }
    dense_layer(h, p->projw, p->projb, n, 16, embedding16, 1);
}

/* -------------------- Predicción unificada de modelo activo -------------------- */

static int argmax_d(const double *a, int n) {
    int k = 0;
    for (int i = 1; i < n; i++) {
        if (a[i] > a[k]) k = i;
    }
    return k;
}

static void softmax5(const double *a, double *p) {
    double top = a[argmax_d(a, 5)];
    double sum = 0.0;
    for (int i = 0; i < 5; i++) {
        p[i] = exp(a[i] - top);
        sum += p[i];
    }
    for (int i = 0; i < 5; i++) p[i] /= sum;
}

int tic3_single_predict(
    const tic3_active_model_t *model,
    const float *raw,
    uint8_t *scratch,
    size_t scratch_len,
    double *scores,
    double *aux
) {
    if (!model || !model->loaded) return TIC3_ERR_NOT_LOADED;
    if (!raw || !scores) return TIC3_ERR_INPUT;
    if (!scratch || scratch_len < model->header.scratch_bytes ||
        ((uintptr_t)scratch % TIC3_BIN_ALIGN) != 0u) {
        return TIC3_ERR_SCRATCH;
    }

    for (int i = 0; i < TIC3_N_SAMPLES * TIC3_N_AXES; i++) {
        if (!isfinite(raw[i]) || fabs((double)raw[i]) >= TIC3_SATURATION_G) {
            return TIC3_ERR_INPUT;
        }
    }

    double local_aux[10] = {0};
    if (!aux) aux = local_aux;
    for (int i = 0; i < 10; i++) aux[i] = 0.0;

    switch (model->header.model_id) {
        case TIC3_MODEL_NAIVE_BAYES: {
            const tic3_nb_view_t *nb = &model->view.nb;
            double z[TIC3_N_FEATS];
            int d = tic3_single_scaled(model, raw, scratch, scratch_len, z);
            for (int c = 0; c < 5; c++) {
                double s = 0.0, norm = 0.0;
                for (int j = 0; j < d; j++) {
                    double v = nb->var[c * d + j];
                    double q = z[j] - nb->theta[c * d + j];
                    norm += log(2.0 * TIC3_PI * v);
                    s += q * q / v;
                }
                aux[c] = log(nb->prior[c]) - 0.5 * (norm + s);
            }
            softmax5(aux, scores);
            return argmax_d(aux, 5);
        }

        case TIC3_MODEL_RANDOM_FOREST: {
            const tic3_rf_view_t *rf = &model->view.rf;
            double z[TIC3_N_FEATS];
            tic3_single_scaled(model, raw, scratch, scratch_len, z);
            for (int c = 0; c < 5; c++) scores[c] = 0.0;
            for (int32_t t = 0; t < rf->trees; t++) {
                int32_t node = rf->roots[t];
                while (rf->left[node] >= 0) {
                    int32_t f = rf->feature[node];
                    node = ((float)z[f] <= rf->threshold[node]) ? rf->left[node] : rf->right[node];
                }
                int32_t leaf = -(rf->left[node] + 1);
                for (int c = 0; c < 5; c++) {
                    scores[c] += rf->leaf_values[leaf * 5 + c];
                }
            }
            for (int c = 0; c < 5; c++) {
                scores[c] /= (double)rf->trees;
                aux[c] = scores[c];
            }
            return argmax_d(scores, 5);
        }

        case TIC3_MODEL_SVM: {
            const tic3_svm_view_t *svm = &model->view.svm;
            double z[TIC3_N_FEATS];
            int d = tic3_single_scaled(model, raw, scratch, scratch_len, z);
            /* Reutiliza `scratch` para `kernel[nsv]` tras terminar FFT/features. */
            double *kernel = (double *)scratch;
            for (int32_t v = 0; v < svm->nsv; v++) {
                double q = 0.0;
                const double *sv_row = svm->sv + (size_t)v * (size_t)d;
                for (int j = 0; j < d; j++) {
                    double diff = z[j] - sv_row[j];
                    q += diff * diff;
                }
                kernel[v] = exp(-svm->gamma * q);
            }
            int32_t start[5] = {0};
            int votes[5] = {0}, ovr[5] = {0}, pair = 0;
            double conf[5] = {0};
            for (int i = 1; i < 5; i++) start[i] = start[i - 1] + svm->n_support[i - 1];
            for (int i = 0; i < 5; i++) {
                for (int j = i + 1; j < 5; j++) {
                    double sum = 0.0;
                    for (int32_t k = 0; k < svm->n_support[i]; k++) {
                        sum += svm->dual[(size_t)(j - 1) * (size_t)svm->nsv + (size_t)(start[i] + k)] *
                               kernel[start[i] + k];
                    }
                    for (int32_t k = 0; k < svm->n_support[j]; k++) {
                        sum += svm->dual[(size_t)i * (size_t)svm->nsv + (size_t)(start[j] + k)] *
                               kernel[start[j] + k];
                    }
                    sum += svm->intercept[pair];
                    aux[pair++] = sum;
                    if (sum > 0.0) votes[i]++; else votes[j]++;
                    if (sum >= 0.0) ovr[i]++; else ovr[j]++;
                    conf[i] += sum;
                    conf[j] -= sum;
                }
            }
            int best = 0;
            for (int i = 0; i < 5; i++) {
                scores[i] = (double)ovr[i] + conf[i] / (3.0 * (fabs(conf[i]) + 1.0));
                if (votes[i] > votes[best]) best = i;
            }
            return best;
        }

        case TIC3_MODEL_CNN_GAF: {
            float embed[32], logits[5];
            cnn_embedding_ws(&model->view.cnn, raw, scratch, embed);
            dense_layer(embed, model->view.cnn.outw, model->view.cnn.outb, 32, 5, logits, 0);
            for (int i = 0; i < 5; i++) aux[i] = (double)logits[i];
            softmax5(aux, scores);
            return argmax_d(aux, 5);
        }

        case TIC3_MODEL_LSTM: {
            float embed[16], logits[5];
            lstm_embedding_ws(&model->view.lstm, raw, scratch, embed);
            dense_layer(embed, model->view.lstm.outw, model->view.lstm.outb, 16, 5, logits, 0);
            for (int i = 0; i < 5; i++) aux[i] = (double)logits[i];
            softmax5(aux, scores);
            return argmax_d(aux, 5);
        }

        case TIC3_MODEL_CNN_LSTM: {
            const tic3_fusion_view_t *fus = &model->view.fusion;
            float both[48], middle[16], logits[5];
            cnn_embedding_ws(&fus->cnn, raw, scratch, both);
            lstm_embedding_ws(&fus->seq, raw, scratch, both + 32);
            dense_layer(both, fus->fus_w1, fus->fus_b1, 48, 16, middle, 1);
            dense_layer(middle, fus->fus_w2, fus->fus_b2, 16, 5, logits, 0);
            for (int i = 0; i < 5; i++) aux[i] = (double)logits[i];
            softmax5(aux, scores);
            return argmax_d(aux, 5);
        }

        default:
            return TIC3_ERR_MODEL_ID;
    }
}
