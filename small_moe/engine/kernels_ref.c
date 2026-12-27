// Plain C kernels: used on x86 and as the reference for the assembly.
#include <math.h>

#include "kernels.h"

// inner loops the compiler can turn into vector code
static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int n)
{
    int32_t s = 0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

float k_quant_vec(const float *x, int n, int8_t *a)
{
    float max = 0;
    for (int i = 0; i < n; i++) {
        float v = fabsf(x[i]);
        max = v > max ? v : max;
    }
    float inv = max > 0 ? 127.0f / max : 0;
    for (int i = 0; i < n; i++)
        a[i] = (int8_t)lrintf(x[i] * inv);
    return max / 127.0f;
}

void k_quant_rows(const float *x, int nin, int cols, int8_t *a, float *sa)
{
    for (int b = 0; b < cols / 32; b++)
        for (int j = 0; j < nin; j++)
            sa[b * nin + j] = k_quant_vec(x + (long)j * cols + 32 * b, 32,
                                          a + 32 * (b * nin + j));
}

void k_q4_gemm(int nblk, const uint8_t *w, const float16 *sw, const int8_t *a,
               const float *sa, int nin, float *out, long prefetch)
{
    (void)prefetch;
    for (int i = 0; i < 4 * nin; i++)
        out[i] = 0;
    for (long b = 0; b < nblk; b++) {
        const uint8_t *block = w + 64 * b;
        // all nibbles at once, then each row is four pieces of 4 bytes
        int8_t lo[64], hi[64], row[4][32];
        for (int i = 0; i < 64; i++) {
            lo[i] = (int8_t)(((block[i] & 15) ^ 8) - 8);
            hi[i] = (int8_t)(((block[i] >> 4) ^ 8) - 8);
        }
        for (int r = 0; r < 4; r++)
            for (int g = 0; g < 4; g++) {
                memcpy(row[r] + 4 * g, lo + 16 * g + 4 * r, 4);
                memcpy(row[r] + 16 + 4 * g, hi + 16 * g + 4 * r, 4);
            }
        for (int r = 0; r < 4; r++) {
            float s = k_f16_to_f32(sw[4 * b + r]);
            for (int j = 0; j < nin; j++) {
                int32_t dot = dot_i8(row[r], a + 32 * (b * nin + j), 32);
                out[4 * j + r] += (float)dot * (s * sa[b * nin + j]);
            }
        }
    }
}

void k_q8_rows(int nrows, int cols, const int8_t *w, const float *sw,
               const int8_t *a, float sa, float *out)
{
    for (int r = 0; r < nrows; r++)
        out[r] = (float)dot_i8(w + (long)r * cols, a, cols) * (sw[r] * sa);
}

float k_rms(const float *x, int n)
{
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += (double)x[i] * x[i];
    return n ? (float)sqrt(sum / n) : 0;
}

void k_scale_mul(float *y, const float *x, const float *w, float s, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = x[i] * w[i] * s;
}

void k_gelu_mul(float *y, const float *gate, const float *up, int n)
{
    for (int i = 0; i < n; i++) {
        float v = gate[i];
        float t = tanhf(0.79788456080286535588f * v * (1.0f + 0.044715f * v * v));
        y[i] = 0.5f * v * (1.0f + t) * up[i];
    }
}

void k_attn_scores(const int8_t *q, int nq, const int8_t *k, long stride,
                   int nkeys, int d, int32_t *out)
{
    for (int i = 0; i < nq; i++)
        for (int j = 0; j < nkeys; j++)
            out[(long)i * nkeys + j] = dot_i8(q + (long)i * d, k + j * stride, d);
}

void k_softmax(float *x, int n)
{
    float max = -INFINITY;
    for (int i = 0; i < n; i++)
        max = x[i] > max ? x[i] : max;
    double sum = 0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max);
        sum += x[i];
    }
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; i++)
        x[i] *= inv;
}

void k_add_values(float *y, const int8_t *v, long stride, const float *weight,
                  int n, int d)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++)
            y[j] += weight[i] * (float)v[i * stride + j];
}

void k_add_heads(float *y, long ystride, int nh, const int8_t *v, long stride,
                 const float *w, int n, int d)
{
    for (int i = 0; i < n; i++)
        for (int h = 0; h < nh; h++) {
            float weight = w[4 * i + h], *out = y + h * ystride;
            for (int j = 0; j < d; j++)
                out[j] += weight * (float)v[i * stride + j];
        }
}

void k_mix_heads(float *y, long ystride, int nh, const int8_t *v, long stride,
                 const int8_t *w, const float *scale, int n, int d)
{
    for (int h = 0; h < nh && n > 0; h++)
        for (int from = 0; from < d; from += 16) {
            int32_t sum[16] = { 0 };
            for (int i = 0; i < n; i++) {
                int32_t weight = w[4 * h + i % 4 + 16 * (i / 4)];
                for (int j = 0; j < 16; j++)
                    sum[j] += weight * v[i * stride + from + j];
            }
            float *out = y + h * ystride + from;
            for (int j = 0; j < 16; j++)
                out[j] = fmaf(scale[h], (float)sum[j], out[j]);
        }
}

float k_mix_round(const float *g, float mul, int n, int8_t *w)
{
    float top = 0;
    for (int i = 0; i < n; i++)
        top = g[i] * mul > top ? g[i] * mul : top;
    int none = !(top >= 1e-30f);
    float back = none ? 0 : 127.0f / top;
    for (int i = 0; i < n; i++) {
        long q = lrintf(g[i] * mul * back);
        w[16 * (i / 4) + i % 4] = (int8_t)(q > 127 ? 127 : q);
    }
    return none ? 0 : top / 127.0f;
}

float k_top_of(const float *x, int n)
{
    float top = 0;
    for (int i = 0; i < n; i++)
        top = x[i] > top ? x[i] : top;
    return top;
}

void k_rope(float *x, const float *cos, const float *sin, int d)
{
    for (int i = 0; i < d / 2; i++) {
        float x0 = x[i], x1 = x[i + d / 2];
        x[i] = x0 * cos[i] - x1 * sin[i];
        x[i + d / 2] = x0 * sin[i] + x1 * cos[i];
    }
}

void k_add(float *y, const float *x, int n)
{
    for (int i = 0; i < n; i++)
        y[i] += x[i];
}

void k_sketch(int ngroup, const uint8_t *bits, int nh, const uint8_t *tab,
              uint16_t *out, int places)
{
    for (long g = 0; g < ngroup; g++) {
        const uint8_t *group = bits + g * places * 16;
        for (int h = 0; h < nh; h++) {
            const uint8_t *table = tab + (long)h * places * 16;
            uint16_t *sum = out + (h * (long)ngroup + g) * K_GROUP;
            memset(sum, 0, K_GROUP * sizeof *sum);
            for (int j = 0; j < places; j++)
                for (int i = 0; i < 16; i++) {
                    int byte = group[16 * j + i];
                    sum[i] = (uint16_t)(sum[i] + table[16 * j + (byte & 15)]);
                    sum[16 + i] = (uint16_t)(sum[16 + i] + table[16 * j + (byte >> 4)]);
                }
        }
    }
}

// H of size 512 (Sylvester order), by the usual butterflies
static void hadamard512(float *x)
{
    for (int half = 1; half < 512; half *= 2)
        for (int start = 0; start < 512; start += 2 * half)
            for (int i = start; i < start + half; i++) {
                float a = x[i], b = x[i + half];
                x[i] = a + b;
                x[i + half] = a - b;
            }
}

void k_turn(float *x, const float *sign1, const float *sign2, int parts)
{
    float y[K_MAX_WIDTH];
    for (int i = 0; i < 512 * parts; i++)
        x[i] *= sign1[i];
    for (int p = 0; p < parts; p++)
        hadamard512(x + 512 * p);
    for (int i = 0; i < 512; i++)
        for (int p = 0; p < parts; p++)
            y[parts * i + p] = x[512 * p + i];
    for (int i = 0; i < 512 * parts; i++)
        y[i] *= sign2[i];
    for (int p = 0; p < parts; p++)
        hadamard512(y + 512 * p);
    for (int i = 0; i < 512 * parts; i++)
        x[i] = y[i] * (1.0f / 512.0f);
}

// idx[0..size) is a heap with the lowest score on top; put "item" there
static void heap_down(const float *score, int *idx, int size, int item)
{
    int at = 0;
    for (;;) {
        int child = 2 * at + 1;
        if (child >= size)
            break;
        if (child + 1 < size && score[idx[child + 1]] < score[idx[child]])
            child++;
        if (!(score[idx[child]] < score[item]))
            break;
        idx[at] = idx[child];
        at = child;
    }
    idx[at] = item;
}

int k_best(const float *score, int n, int k, int *idx)
{
    if (k > n)
        k = n;
    if (k <= 0)
        return 0;
    // the first k, each one moved up to its place in the heap
    for (int i = 0; i < k; i++) {
        int at = i;
        while (at && score[i] < score[idx[(at - 1) / 2]]) {
            idx[at] = idx[(at - 1) / 2];
            at = (at - 1) / 2;
        }
        idx[at] = i;
    }
    for (int i = k; i < n; i++)
        if (score[i] > score[idx[0]])       // the threshold
            heap_down(score, idx, k, i);
    return k;
}

// ---- matrices with fixed ranges ---------------------------------------------

// clamp(rint(v)) to int8; a NaN gives 0
static inline int32_t to_int8(float v)
{
    if (v >= 127.0f)
        return 127;
    if (v <= -128.0f)
        return -128;
    return v == v ? (int32_t)lrintf(v) : 0;
}

void k_quant_fixed(const float *x, int nin, int cols, float si, int8_t *a,
                   int32_t *sum)
{
    for (int j = 0; j < nin; j++) {
        int32_t total = 0;
        for (int c = 0; c < cols; c++) {
            int32_t v = to_int8(x[(long)j * cols + c] / si);
            a[64 * ((long)(c / 64) * nin + j) + c % 64] = (int8_t)v;
            total += v;
        }
        sum[j] = total;
    }
}

// one block, unpacked to 4 rows of 64, times every input
static inline void add_rows(int8_t row[4][64], const int8_t *a, int nin,
                            int32_t *out)
{
    for (int j = 0; j < nin; j++)
        for (int r = 0; r < 4; r++)
            out[4 * j + r] += dot_i8(row[r], a + 64 * j, 64);
}

void k_n4_gemm(int nblk, const uint8_t *w, const int8_t *a, int nin,
               int32_t *out, long prefetch)
{
    (void)prefetch;
    memset(out, 0, 4 * (size_t)nin * sizeof *out);
    for (long b = 0; b < nblk; b++) {
        int8_t row[4][64];
        for (int h = 0; h < 2; h++) {
            const uint8_t *half = w + 128 * b + 64 * h;
            int8_t lo[64], hi[64];
            for (int i = 0; i < 64; i++) {
                lo[i] = (int8_t)(half[i] & 15);
                hi[i] = (int8_t)(half[i] >> 4);
            }
            for (int r = 0; r < 4; r++)
                for (int g = 0; g < 4; g++) {
                    memcpy(row[r] + 32 * h + 4 * g, lo + 16 * g + 4 * r, 4);
                    memcpy(row[r] + 32 * h + 16 + 4 * g, hi + 16 * g + 4 * r, 4);
                }
        }
        add_rows(row, a + 64 * b * nin, nin, out);
    }
}

void k_n2_gemm(int nblk, const uint8_t *w, const int8_t *a, int nin,
               int32_t *out, long prefetch)
{
    (void)prefetch;
    memset(out, 0, 4 * (size_t)nin * sizeof *out);
    for (long b = 0; b < nblk; b++) {
        const uint8_t *block = w + 64 * b;
        int8_t field[4][64], row[4][64];    // field[s]: bits 2s of all bytes
        for (int s = 0; s < 4; s++)
            for (int i = 0; i < 64; i++)
                field[s][i] = (int8_t)((block[i] >> (2 * s)) & 3);
        for (int r = 0; r < 4; r++)
            for (int s = 0; s < 4; s++)
                for (int g = 0; g < 4; g++)
                    memcpy(row[r] + 16 * s + 4 * g, field[s] + 16 * g + 4 * r, 4);
        add_rows(row, a + 64 * b * nin, nin, out);
    }
}

void k_fixed_out(const int32_t *acc, int32_t off, const float *f, float so,
                 float *y, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = (float)to_int8((float)(acc[i] - off) * f[i]) * so;
}

void k_fixed_round(float *y, int n, float so)
{
    for (int i = 0; i < n; i++)
        y[i] = (float)to_int8(y[i] / so) * so;
}

void k_n2_rows(int nrows, long stride, const uint8_t *w, const int8_t *a,
               int cols, int32_t *out)
{
    for (long r = 0; r < nrows; r++) {
        const uint8_t *row = w + r * stride;
        int32_t total = 0;
        for (int c = 0; c < cols / 64; c++) {
            int8_t n[64];
            for (int s = 0; s < 4; s++)
                for (int i = 0; i < 16; i++)
                    n[16 * s + i] = (int8_t)((row[16 * c + i] >> (2 * s)) & 3);
            total += dot_i8(n, a + 64 * c, 64);
        }
        out[r] = total;
    }
}
