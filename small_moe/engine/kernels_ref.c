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

// ---- the model with experts --------------------------------------------------
void k_q8_gemm(int nblk, const uint8_t *w, const float16 *sw, const int8_t *a,
               const float *sa, int nin, float *out, long prefetch)
{
    (void)prefetch;
    for (int i = 0; i < 4 * nin; i++)
        out[i] = 0;
    for (long b = 0; b < nblk; b++) {
        const int8_t *block = (const int8_t *)w + 128 * b;
        int8_t row[4][32];
        for (int g = 0; g < 8; g++)
            for (int r = 0; r < 4; r++)
                memcpy(row[r] + 4 * g, block + 16 * g + 4 * r, 4);
        for (int r = 0; r < 4; r++) {
            float s = k_f16_to_f32(sw[4 * b + r]);
            for (int j = 0; j < nin; j++) {
                int32_t dot = dot_i8(row[r], a + 32 * (b * nin + j), 32);
                out[4 * j + r] = fmaf((float)dot, s * sa[b * nin + j], out[4 * j + r]);
            }
        }
    }
}

void k_block_sums(const int8_t *a, const float *sa, int nblk, int nin, float *sum)
{
    for (long i = 0; i < (long)nblk * nin; i++) {
        int32_t s = 0;
        for (int c = 0; c < 32; c++)
            s += a[32 * i + c];
        sum[i] = (float)s * sa[i];
    }
}

void k_offsets_add(int nblk, const float16 *off, const float *sum, int nin, float *out)
{
    for (long b = 0; b < nblk; b++)
        for (int r = 0; r < 4; r++) {
            float o = k_f16_to_f32(off[4 * b + r]);
            for (int j = 0; j < nin; j++)
                out[4 * j + r] = fmaf(o, sum[b * nin + j], out[4 * j + r]);
        }
}

// the 8 lanes of a dot product, added up
static inline float lanes(const float *l)
{
    return ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]));
}

static inline float dot_f32(const float *a, const float *b, int n)
{
    float l[8] = { 0 };
    for (int i = 0; i < n; i += 8)
        for (int j = 0; j < 8; j++)
            l[j] = fmaf(a[i + j], b[i + j], l[j]);
    return lanes(l);
}

void k_f32_rows(int nrows, int cols, const float *w, const float *x, float *y)
{
    for (long r = 0; r < nrows; r++)
        y[r] = dot_f32(w + r * cols, x, cols);
}

void k_kda_step(float *restrict m, const float *restrict keep, const float *restrict k,
                const float *restrict v, const float *restrict q, float beta,
                float scale, float *restrict out)
{
    for (int j = 0; j < 128; j++, m += 128) {
        for (int i = 0; i < 128; i++)
            m[i] *= keep[i];
        float d = (v[j] - dot_f32(m, k, 128)) * beta;
        for (int i = 0; i < 128; i++)
            m[i] = fmaf(k[i], d, m[i]);
        out[j] = dot_f32(m, q, 128) * scale;
    }
}

// e^x, the same steps in every version: x held to [-87, 88], x = n ln 2 + r with
// n = rint(x log2 e), a polynomial of degree 5 for e^r (fused steps), times 2^n.
// Relative error below 4e-7.
static inline float exp1(float x)
{
    x = x > 88.0f ? 88.0f : x < -87.0f ? -87.0f : x;
    float n = rintf(x * 0x1.715476p+0f);
    float r = fmaf(-n, 0x1.62e4p-1f, x);
    r = fmaf(-n, 0x1.7f7d1cp-20f, r);
    float p = 0x1.10621ep-7f;
    p = fmaf(p, r, 0x1.572adap-5f);
    p = fmaf(p, r, 0x1.5557bp-3f);
    p = fmaf(p, r, 0x1.fffdfap-2f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    uint32_t u;
    memcpy(&u, &p, 4);
    u += (uint32_t)(n == n ? (int32_t)n : 0) << 23;
    memcpy(&p, &u, 4);
    return p;
}

void k_exp_mul(float *y, const float *x, float mul, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = exp1(x[i] * mul);
}

void k_silu_mul(float *y, const float *gate, const float *up, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = gate[i] / (1.0f + exp1(-gate[i])) * up[i];
}

void k_sigmoid(float *y, const float *x, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = 1.0f / (1.0f + exp1(-x[i]));
}

void k_conv_silu(float *y, const float *a, const float *b, const float *c,
                 const float *d, const float *w, int n)
{
    for (int i = 0; i < n; i++) {
        float sum = a[i] * w[4 * i];
        sum = fmaf(b[i], w[4 * i + 1], sum);
        sum = fmaf(c[i], w[4 * i + 2], sum);
        sum = fmaf(d[i], w[4 * i + 3], sum);
        y[i] = sum / (1.0f + exp1(-sum));
    }
}

void k_l2_norm(float *y, const float *x, float eps, int d)
{
    float s = 1.0f / sqrtf(dot_f32(x, x, d) + eps);
    for (int i = 0; i < d; i++)
        y[i] = x[i] * s;
}

void k_rope_pairs(float *x, const float *cos, const float *sin, int d)
{
    for (int i = 0; i < d / 2; i++) {
        float x0 = x[2 * i], x1 = x[2 * i + 1];
        x[2 * i] = x0 * cos[i] - x1 * sin[i];
        x[2 * i + 1] = x0 * sin[i] + x1 * cos[i];
    }
}

void k_fix_add(int64_t *acc, const float *x, float weight, int n)
{
    for (int i = 0; i < n; i++)
        acc[i] += llrint((double)x[i] * weight * 4294967296.0);
}

void k_fix_out(float *y, const int64_t *acc, const float *add, int n)
{
    for (int i = 0; i < n; i++) {
        float v = (float)((double)acc[i] * (1.0 / 4294967296.0));
        y[i] = (v + add[i]) + y[i];
    }
}

void k_repack_q4(uint8_t *out, const uint8_t *src, int rows, int nblk, int step)
{
    for (int g = 0; g < rows / 4; g++, out += (size_t)nblk * 72) {
        uint8_t *sw = out + (size_t)nblk * 64;
        for (int b = 0; b < nblk; b++)
            for (int r = 0; r < 4; r++) {
                const uint8_t *q = src + (size_t)step * ((size_t)(4 * g + r) * nblk + b);
                memcpy(sw + 8 * b + 2 * r, q, 2);
                for (int c = 0; c < 16; c++)    // nibble n - 8 -> two's complement
                    out[64 * b + 16 * (c / 4) + 4 * r + c % 4] = q[step - 16 + c] ^ 0x88;
            }
    }
}
