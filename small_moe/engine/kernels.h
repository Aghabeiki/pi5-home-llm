// Kernels of the engine. kernels_ref.c is the plain C version (x86 and tests),
// kernels_arm.s the Cortex-A76 version. Same names, same arguments, same
// integer results. Nothing here needs any alignment (16 bytes or more is faster).
// Arrays given to one call must not overlap, unless a line below says so.
//
// Matrix q4x4: blocks of 4 rows x 32 columns, 64 bytes of signed 4-bit weights,
// and 4 f16 scales per block (one per row) in a separate array sw[nblk][4].
// Byte i (0..15) of group g (0..3), at w[64 * block + 16 * g + i]:
//   low nibble:  row i/4, column      4g + i%4
//   high nibble: row i/4, column 16 + 4g + i%4
// Nibbles are two's complement, -8..7. A Q4_0 nibble n stands for n - 8, which
// is (n ^ 8) here; the Q4_0 scale of that row and 32 columns goes into sw.
#ifndef KERNELS_H
#define KERNELS_H

#include <stdint.h>
#include <string.h>

// half precision number, kept as its 16 bits
typedef uint16_t float16;

static inline float16 k_f32_to_f16(float f)     // nearest, ties to even
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, v = u & 0x7fffffff, r;
    if (v >= 0x7f800000)                        // inf, nan
        return (float16)(sign | (v > 0x7f800000 ? 0x7e00 : 0x7c00));
    if (v >= 0x477ff000)                        // too large
        return (float16)(sign | 0x7c00);
    if (v >= 0x38800000) {                      // normal
        r = v - (112u << 23);
        r = (r + 0xfff + ((r >> 13) & 1)) >> 13;
    } else if (v <= 0x33000000) {               // rounds to zero
        r = 0;
    } else {                                    // subnormal
        uint32_t shift = 126 - (v >> 23);
        uint32_t m = (v & 0x7fffff) | 0x800000;
        r = (m + (1u << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift;
    }
    return (float16)(sign | r);
}

static inline float k_f16_to_f32(float16 h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff, u;
    float f;
    if (e == 0) {
        f = (float)m * 0x1p-24f;
        return sign ? -f : f;
    }
    u = sign | (m << 13) | (e == 31 ? 0x7f800000u : (e + 112) << 23);
    memcpy(&f, &u, 4);
    return f;
}

// x[nin][cols] -> int8 a[cols/32][nin][32] and sa[cols/32][nin]. Every 32 values
// have their own scale (Q8_0 rule: max|x| / 127, nearest, ties to even; all
// zero -> scale 0). cols is a multiple of 32, nin is 1..4.
void k_quant_rows(const float *x, int nin, int cols, int8_t *a, float *sa);

// The same rule with one scale for the whole vector (for k_q8_rows and the chat
// memory). Returns the scale. Any n.
float k_quant_vec(const float *x, int n, int8_t *a);

// out[j][row] = sum over blocks of sw[b][row] * sa[b][j] * sum(w * a[b][j])
// a[nblk][nin][32], sa[nblk][nin] as k_quant_rows writes them; nin is 1..4.
// out[nin][4] is overwritten (zeros for nblk 0). One call does 4 rows of the
// matrix. prefetch: how many bytes ahead in w to ask for (0: no look-ahead).
void k_q4_gemm(int nblk, const uint8_t *w, const float16 *sw, const int8_t *a,
               const float *sa, int nin, float *out, long prefetch);

// Output list: int8 rows w[nrows][cols], one scale per row. a[cols] with one
// scale sa. out[r] = sw[r] * sa * sum(w[r] * a). cols is a multiple of 16.
void k_q8_rows(int nrows, int cols, const int8_t *w, const float *sw,
               const int8_t *a, float sa, float *out);

// Root of the mean of x^2 (no epsilon). 0 for n = 0. Any n.
float k_rms(const float *x, int n);

// y[i] = x[i] * w[i] * s. y may be x. Any n.
void k_scale_mul(float *y, const float *x, const float *w, float s, int n);

// y[i] = gelu(gate[i]) * up[i], gelu(v) = v/2 * (1 + tanh(sqrt(2/pi) * v *
// (1 + 0.044715 v^2))). y may be gate or up. Any n.
void k_gelu_mul(float *y, const float *gate, const float *up, int n);

// out[qi * nkeys + ki] = sum(q[qi][0..d) * key ki), queries q[nq][d] in one
// piece, key ki at k + ki * stride. d is a multiple of 16.
void k_attn_scores(const int8_t *q, int nq, const int8_t *k, long stride,
                   int nkeys, int d, int32_t *out);

// x -> softmax(x), in place. Values may be -inf (they become 0). At least one
// value must be finite.
void k_softmax(float *x, int n);

// y[j] += sum over i < n of weight[i] * v[i * stride + j], j < d. Put the scale
// of vector i into weight[i]. d is a multiple of 16.
void k_add_values(float *y, const int8_t *v, long stride, const float *weight,
                  int n, int d);

// k_add_values for up to 4 heads that look at the same vectors, with the same
// results bit for bit: y[h * ystride + j] += sum over i < n of w[4 * i + h] *
// v[i * stride + j], h < nh (1..4), j < d, added in the order of i. w holds 4
// per vector, whatever nh is. d is a multiple of 16.
void k_add_heads(float *y, long ystride, int nh, const int8_t *v, long stride,
                 const float *w, int n, int d);

// The same sums with the weights in whole numbers, one scale per head:
// y[h * ystride + j] += scale[h] * (float)(sum over i < n of
// w[4 * h + i % 4 + 16 * (i / 4)] * v[i * stride + j]), h < nh (1..4), j < d.
// w holds 16 bytes per 4 vectors: 4 of them for each head (also for heads from
// nh on; those are not looked at). The sum is in int32 (it must fit), then one
// fused multiply-add. n is a multiple of 4, d a multiple of 16; n = 0 leaves y.
void k_mix_heads(float *y, long ystride, int nh, const int8_t *v, long stride,
                 const int8_t *w, const float *scale, int n, int d);

// The weights of one head for k_mix_heads. With top = the largest g[i] * mul
// (no value below 0, no NaN): w[16 * (i / 4) + i % 4] = rint(g[i] * mul *
// (127 / top)), at most 127, for i < n. Returns the scale top / 127. If top is
// below 1e-30 the weights and the scale are 0. n is a multiple of 4; no other
// byte of w is written.
float k_mix_round(const float *g, float mul, int n, int8_t *w);

// The largest of x[0..n) and 0. No NaN. Any n.
float k_top_of(const float *x, int n);

// Rotary positions, pairs (x[i], x[i + d/2]) for i < d/2 (ggml's NEOX order,
// used by gemma4): x[i] = x0 * cos[i] - x1 * sin[i],
// x[i + d/2] = x0 * sin[i] + x1 * cos[i]. d is a multiple of 8.
void k_rope(float *x, const float *cos, const float *sin, int d);

// y[i] += x[i]. Any n.
void k_add(float *y, const float *x, int n);

// ---- the sketch of the output list ------------------------------------------
// Every word of the list is `width` sign bits (of its rest after the main
// directions, turned by k_turn). width is 512 * parts, parts 3 (E2B, 1536) or
// 5 (E4B, 2560). Words are kept in groups of 32. A nibble place is 4 bits.
#define K_GROUP 32                              // words per group
#define K_MAX_PLACES 640                        // 2560 / 4
#define K_MAX_WIDTH 2560
// the largest table entry for so many places: the 16-bit sums must hold it
#define K_ENTRY(places) ((places) <= 512 ? 127 : 65535 / (places))

// bits[ngroup][places][16]: group g holds words 32g..32g+31. At place j (dims
// 4j..4j+3 of the turned rest) byte i holds two words: low nibble word 32g+i,
// high nibble word 32g+16+i. Bit b of a nibble is 1 if dim 4j+b is >= 0.
// tab[nh][places][16], nh 1..5: for each state, the part of the score for nibble
// value v at place j, 0..K_ENTRY(places) (the caller shifts it to be >= 0, one
// scale for the whole state). out[h * ngroup * 32 + w] = sum over j of
// tab[h][j][nibble of word w at j]: at most 65,280, so 16 bits hold it. Larger
// entries are not allowed. places is a multiple of 128. Each group is read once for all nh. out is overwritten. To use
// several threads, split the groups: every call then writes its own block
// [nh][its ngroup * 32], with state h starting at its ngroup * 32 * h.
void k_sketch(int ngroup, const uint8_t *bits, int nh, const uint8_t *tab,
              uint16_t *out, int places);

// The fixed rotation of 512 * parts values (parts 3 or 5), in place; converter
// and engine both use it. sign1 and sign2 hold +1.0f or -1.0f. H is the Hadamard matrix of size
// 512 in Sylvester order, H[r][c] = (-1)^popcount(r & c), not normalised.
//   1. x[i] *= sign1[i]
//   2. x[512p .. 512p+511] = H * the same piece, p < parts
//   3. y[parts * i + p] = x[512p + i], i < 512, p < parts
//   4. y[k] *= sign2[k]
//   5. y[512p .. 512p+511] = H * the same piece, p < parts
//   6. x[k] = y[k] / 512
// Each H stretches by sqrt(512), so lengths (and dot products) stay the same.
void k_turn(float *x, const float *sign1, const float *sign2, int parts);

// Writes into idx the places of the k highest of score[0..n), in any order, and
// returns how many: min(k, n), 0 if either is <= 0. Of equal scores any may be
// taken. No NaN.
int k_best(const float *score, int n, int k, int *idx);

// ---- matrices with fixed ranges (whole numbers inside, no scale per block) ---
// Columns are multiples of 64. Inputs: a[cols/64][nin][64] int8, nin 1..4.
// "rint": nearest, ties to even. "clamp": to -128..127, after rint (also for
// huge and infinite values; a NaN gives 0). Results may be -128..127 only, and
// a zero result is +0.0. A range of 0 (si or so: nothing is rounded) is the
// caller's business: these kernels need si > 0 and so > 0.

// x[nin][cols] -> a[cols/64][nin][64] = clamp(rint(x / si)) (a real division),
// and sum[j] = the sum of input j's a over all columns, j < nin.
void k_quant_fixed(const float *x, int nin, int cols, float si, int8_t *a,
                   int32_t *sum);

// Block of a 4-bit matrix: 4 rows x 64 columns, 128 bytes, two halves of 64
// bytes (columns 0-31, then 32-63), each in the order of q4x4 above: byte i of
// group g of half h, at w[128 * block + 64 * h + 16 * g + i]:
//   low nibble:  row i/4, column 32h +      4g + i%4
//   high nibble: row i/4, column 32h + 16 + 4g + i%4
// The nibble is unsigned: n = weight + 8, 0..15.
// out[j][row] = sum over all columns of n * a (out[nin][4] is overwritten, zeros
// for nblk 0). The caller takes off 8 * sum[j]. prefetch as for k_q4_gemm.
void k_n4_gemm(int nblk, const uint8_t *w, const int8_t *a, int nin,
               int32_t *out, long prefetch);

// Block of a 2-bit matrix: 4 rows x 64 columns, 64 bytes. Byte i (0..15) of
// group g (0..3), at w[64 * block + 16 * g + i], holds 4 weights of row i/4:
// bits 2b..2b+1 (b 0..3) are column 16b + 4g + i%4. n = weight + 2, 0..3.
// Result as k_n4_gemm; the caller takes off 2 * sum[j].
void k_n2_gemm(int nblk, const uint8_t *w, const int8_t *a, int nin,
               int32_t *out, long prefetch);

// y[i] = clamp(rint((float)(acc[i] - off) * f[i])) * so. Any n. f is per row
// (si * sw / so). acc[i] - off must fit in 32 bits.
void k_fixed_out(const int32_t *acc, int32_t off, const float *f, float so,
                 float *y, int n);

// y[i] = clamp(rint(y[i] / so)) * so, in place. Any n.
void k_fixed_round(float *y, int n, float so);

// 2-bit output list: row r is the cols/4 bytes at w + r * stride, in pieces of
// 16 bytes (64 columns): bits 2b..2b+1 of byte i of piece c are column
// 64c + 16b + i, n = weight + 2. a[cols] (k_quant_fixed with nin 1).
// out[r] = sum of n * a over the row; the caller takes off 2 * sum.
void k_n2_rows(int nrows, long stride, const uint8_t *w, const int8_t *a,
               int cols, int32_t *out);

// ---- the model with experts (moe.c) -----------------------------------------
// Matrix q8x4: blocks of 4 rows x 32 columns, 128 bytes of int8 weights, and 4
// f16 scales per block in sw[nblk][4]. Byte 16g + 4r + c (g 0..7) is row r,
// column 4g + c. Arguments and result as k_q4_gemm.
void k_q8_gemm(int nblk, const uint8_t *w, const float16 *sw, const int8_t *a,
               const float *sa, int nin, float *out, long prefetch);

// The kernels of this part give the same bits in both versions, floats included.

// Q4_1 weights are d * (n - 8) + offset with one offset per row and 32 columns.
// The offset part needs, of every piece of 32 input values, sa * (their sum):
// sum[b * nin + j], b < nblk, j < nin, for a and sa as k_quant_rows writes them.
void k_block_sums(const int8_t *a, const float *sa, int nblk, int nin, float *sum);

// out[j][row] += off[b][row] * sum[b * nin + j], added in the order of b.
void k_offsets_add(int nblk, const float16 *off, const float *sum, int nin, float *out);

// Float matrix times vector: y[r] = sum of w[r * cols + c] * x[c]. cols is a
// multiple of 8. The sum is made in 8 lanes (c mod 8), added as
// ((l0+l4) + (l2+l6)) + ((l1+l5) + (l3+l7)); other versions must keep that order.
void k_f32_rows(int nrows, int cols, const float *w, const float *x, float *y);

// The linear attention of one head for one word. m[128][128] is the state, row j
// belongs to value j. In one pass over m, row by row:
//   m[j][i] *= keep[i];  d = (v[j] - dot(m[j], k)) * beta;
//   m[j][i] += k[i] * d;  out[j] = dot(m[j], q) * scale
// Dot products in 8 lanes as k_f32_rows.
void k_kda_step(float *m, const float *keep, const float *k, const float *v,
                const float *q, float beta, float scale, float *out);

// The exp of the next four is our own, the same in both versions (argument held
// to [-87, 88], relative error below 4e-7).

// y[i] = exp(x[i] * mul). y may be x. Any n.
void k_exp_mul(float *y, const float *x, float mul, int n);

// y[i] = gate[i] / (1 + exp(-gate[i])) * up[i]. y may be gate or up. Any n.
void k_silu_mul(float *y, const float *gate, const float *up, int n);

// y[i] = 1 / (1 + exp(-x[i])). y may be x. Any n.
void k_sigmoid(float *y, const float *x, int n);

// The convolution of the linear attention: s = a[i] * w[4i] + b[i] * w[4i + 1] +
// c[i] * w[4i + 2] + d[i] * w[4i + 3] (added in this order, fused), y[i] =
// s / (1 + exp(-s)). n is a multiple of 4.
void k_conv_silu(float *y, const float *a, const float *b, const float *c,
                 const float *d, const float *w, int n);

// y[i] = x[i] / sqrt(sum of x^2 + eps). d is a multiple of 8, the sum in 8 lanes
// as k_f32_rows. y may be x.
void k_l2_norm(float *y, const float *x, float eps, int d);

// Rotary positions on neighbours (ggml's NORM order): for i < d/2
// x[2i] = x0 * cos[i] - x1 * sin[i], x[2i + 1] = x0 * sin[i] + x1 * cos[i].
void k_rope_pairs(float *x, const float *cos, const float *sin, int d);

// acc[i] += rint((double)x[i] * weight * 2^32). Whole numbers, so that the sum
// of the experts of a word does not depend on which one came first. Any n.
void k_fix_add(int64_t *acc, const float *x, float weight, int n);

// y[i] = ((float)(acc[i] * 2^-32) + add[i]) + y[i]: the sum of the experts, the
// shared part and the value before. Any n.
void k_fix_out(float *y, const int64_t *acc, const float *add, int n);

// rows x (32 nblk) Q4_0 or Q4_1 blocks of a GGUF (step 18 or 20 bytes: f16
// scale, for Q4_1 also f16 minimum, 16 bytes of nibbles; row after row) -> q4x4:
// per 4 rows [nblk * 64 weights][nblk * 4 f16 scales]. The minima are not used.
// rows is a multiple of 4.
void k_repack_q4(uint8_t *out, const uint8_t *src, int rows, int nblk, int step);

#endif
