// The calculation of gemma4 (llama.cpp's gemma4.cpp / gemma4-assistant.cpp) on
// the converted file.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "kernels.h"
#include "convert.h"
#include "model.h"
#include "moe.h"
#include "pool.h"

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

#define MAX_LAYER 64
#define A_LAYER 8
#define RING 2560               // sliding layers: 512 looked at + 2048 to go back
#define GROW 1024               // full layers grow in these steps
#define TILE (64 * 1024)        // weight bytes of one piece of a matrix (default)
#define RAM_WORDS 4             // up to this many words a matrix waits for the RAM
#define ATT_WORDS 8             // most words in one piece of attention
#define ATT_HEADS 8             // most heads
#define ATT_BYTES 16384         // keys of one step of attention (values: twice)
// Attention values. A block is one step of keys, a pair of heads (0-1, 2-3, ...)
// and one word; its top is its largest softmax weight. High halves: from
// ATT_BIG added exactly (floats), below ATT_TINY left out, between them in
// whole numbers. Low halves (they count 1/254): from ATT_BIG exactly, from
// ATT_LOW in whole numbers, else left out. The phone model has no ATT_LOW: its
// low halves are left out only below ATT_TINY.
// 4-bit model, 89 places of a 3,000-word English text against all exact: the
// same next word 88 of 89, mean size of the change of its log chance 0.038, no
// drift. Leaving out only the least 0.01 % of the low halves already gives 85
// of 89 and 0.025: most of it is rounding noise. About 4 % of the blocks are
// exact, 84 % of the low halves are left out.
// Phone model, 323 words of the reference answers (all exact: 309 the same, the
// largest margin of a different word 1.09): with ATT_LOW 0.05 only 301 and
// 2.06, without it 308 and 1.09.
#define ATT_TINY 1e-5f
#define ATT_LOW 0.05f
#define ATT_BIG 0.2f
#define CACHE 256               // words whose table rows are kept
#define OUT_ITEM 2048           // output rows per piece of work
#define REFINE 256              // full list: best words that are computed again, finer
#define STATES 5                // most output states in one pass
#define SK_DIM 32               // main directions of the sketch
#define SK_CHUNK 16             // groups of 32 words per piece of work
#define NO_LIMIT 64             // threads: as many as the pool has

// T_Q4: the normal model's matrices. The phone model's have fixed ranges:
// T_N4 and T_N2 with f = si * sw / so per row, T_I8 with sw as f.
typedef struct { const uint8_t *w; int rows, cols, type; const float *f; float si, so; } Mat;
// one scale per row; int8 rows, or (T_N2R) 2-bit rows of cols / 4 bytes
typedef struct { const int8_t *w; const float *s; int rows, cols; } Rows;

// Some places of the keys and values are always larger than others, and one
// scale for a whole vector then leaves few steps for the small ones. So every
// place is divided by its usual size before it is stored in 8 bits (`less`),
// and the query or the result is multiplied by it (`more`). The usual size is
// the length of that row of the matrix. The error of a score falls by a third.
typedef struct { float *less, *more; } Even;    // [key/value heads][d]

typedef struct {
    Mat q, k, v, o, gate, up, down, ig, proj;
    const float *attn_norm, *q_norm, *k_norm, *post_attn, *ffn_norm, *post_ffw, *post_norm;
    Even even_k, even_v;        // of layers with an own chat memory
    float scale;
    int sliding, d;
} Layer;

typedef struct { int id, has_ple; float *emb, *ple; } Entry;

#define KV_HEADS 2              // most key/value heads

typedef struct {                // one key/value head
    int8_t *k, *v;              // k: d per word, v: 2 * d (quant2)
    float *sk, *sv;
} KvHead;

typedef struct {                // chat memory of one layer
    int d, sliding, cap, heads;
    const Layer *l;
    KvHead head[KV_HEADS];
} Kv;

struct Ctx {
    Model *m;
    int len, hi, lo, max;       // lo: oldest word still in the rings after a load
    int top;                    // most words since the last drop: what the memory holds
    int begin;                  // system text and tools end here, 0: unknown
    int *words;
    Kv kv[MAX_LAYER];
    MoeCtx *moe;                // with experts: made when first needed
};

struct Model {
    const uint8_t *map;
    size_t size;
    const SmeHead *h;
    const SmeTensor *tab;
    int gguf, width, vocab, n_layer, n_own, n_ple, n_head, a_layer, a_width, a_head;
    int n_kv;                   // key/value heads; every one serves n_head / n_kv heads
    Layer layer[MAX_LAYER], a[A_LAYER];
    Mat a_pre, a_post, a_out;
    Rows ple_proj, out;
    const float *ple_norm, *out_norm, *a_norm, *rope_full, *a_rope;
    float theta_s, theta_f;
    Tok *tok;
    uint8_t *listed;            // word list: 1 for the words the model may write
    float *scores;              // helper: one score per word
    // sketch of the output list
    const float *sk_basis, *sk_sign, *sk_f;
    Mat sk_p;
    const uint8_t *sk_bits;
    int places;                 // width / 4
    int best;                   // words scored exactly after the sketch
    // the output states of the last model_pass
    const float *ph;
    int nh, full, have;         // have: the scores of all words are computed
    float *all;                 // [STATES][vocab]
    int8_t *hi, *lo;            // [STATES][width]
    float hs[STATES];
    int32_t sum_hi[STATES], sum_lo[STATES];     // phone: of the values of hi and lo
    uint8_t *sk_tab;            // [STATES][places][16]
    float inv[STATES], off[STATES], up_s[STATES];
    int8_t up[STATES * SK_DIM]; // the state along the main directions
    Entry cache[CACHE];
    // work space
    long prefetch;
    float *x, *t1, *t2, *t3, *t4, *ple, *qr, *kr, *vr, *o;
    int8_t *qa, *qq;
    int32_t qsum[BATCH];        // phone: the sum of every quantized row
    int phone;                  // 2- and 4-bit matrices with fixed ranges
    uint64_t emb_scales, ple_scales;    // phone: in the source file
    FILE *states;               // tests: every layer of the first pass
    float *qs, *sq;
    int threads, scratch, att_cap;  // scratch: attention buffers made
    float **att_f;
    int cap_all, cap_ram;       // most threads for any job, for jobs that wait for RAM
    long tile;                  // bytes
    int att_floats;             // attention values all in floats, to measure against
    int in_helper;
    double sec[PARTS];          // main thread, per kind of step
    double ram_sec, ram_bytes;  // of the matrix jobs that wait for the RAM
    int debug, phase;
    ModelStats st;              // st.busy is filled from busy when asked
    struct { _Alignas(64) double s; } busy[MODEL_LAYERS];   // a cache line per thread
    // the model with experts (NULL: Gemma)
    Moe *moe;
    ExpertStats got;                // counts not yet taken with model_experts
    double got_bytes;           // the same for model_stats
    long room_mb;               // -1: all
    int quiet, warming;
    double saved_at;            // of the use file
};

static void *xmalloc(size_t n)
{
    void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
    if (!p) {
        fprintf(stderr, "sme: out of memory (%zu bytes)\n", n);
        exit(1);
    }
    return p;
}

// ---- threads ----
typedef void (*item_fn)(void *arg, int item, int worker);
typedef struct { item_fn fn; void *arg; int n; atomic_int next; Model *count; } Job;

static double clock_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static void job_run(void *arg, int id, int n)
{
    (void)n;
    Job *j = arg;
    int i;
    double since = j->count ? clock_s() : 0;
    while ((i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->n)
        j->fn(j->arg, i, id);
    if (j->count)
        j->count->busy[id].s += clock_s() - since;
}

static void par_max(Model *m, int n, item_fn fn, void *arg, int max)
{
    Job j = { fn, arg, n, 0, m->debug ? m : NULL };
    if (m->debug)
        m->st.jobs++;
    if (n <= 1 || pool_size() == 1 || max <= 1) {
        double since = m->debug ? clock_s() : 0;
        for (int i = 0; i < n; i++)
            fn(arg, i, 0);
        if (m->debug)
            m->busy[0].s += clock_s() - since;
        return;
    }
    pool_run_any(job_run, &j, max);     // a busy core does not hold up the pass
}

static void par(Model *m, int n, item_fn fn, void *arg)
{
    par_max(m, n, fn, arg, m->cap_all);
}

// for jobs that move more bytes than they calculate
static void par_ram(Model *m, int n, item_fn fn, void *arg)
{
    par_max(m, n, fn, arg, m->cap_ram < m->cap_all ? m->cap_ram : m->cap_all);
}

// ---- time per kind of step (one cheap clock read at each end) ----
static void spent(Model *m, int part, double since)
{
    if (!m->in_helper)          // the helper's steps count as the helper
        m->sec[part] += clock_s() - since;
}

// x as two int8 vectors: x = s * (hi + lo / 254). Returns s.
static float quant2(const float *x, int n, int8_t *hi, int8_t *lo)
{
    float s = k_quant_vec(x, n, hi), back = s > 0 ? 254.0f / s : 0;
    for (int i = 0; i < n; i++)
        lo[i] = (int8_t)lrintf((x[i] - s * (float)hi[i]) * back);
    return s;
}

// ---- matrix products ----
static double mat_bytes(const Mat *w)
{
    double rows = w->rows, cols = w->cols;
    switch (w->type) {
    case T_Q4: return rows / 4 * (cols / 32) * 72;
    case T_N4: return rows * cols / 2;
    case T_N2: return rows * cols / 4;
    }
    return rows * cols;                             // T_I8
}

// quantize nw rows of x (cols values each) once, for one or more matrices with
// the same input range (w: one of them)
typedef struct { Model *m; const Mat *w; const float *x; int nw, cols; } Quant;

static void quant_item(void *arg, int g, int worker)
{
    (void)worker;
    Quant *q = arg;
    Model *m = q->m;
    int nin = q->nw - 4 * g < 4 ? q->nw - 4 * g : 4;
    const float *x = q->x + (size_t)4 * g * q->cols;
    int8_t *a = m->qa + (size_t)4 * g * q->cols;
    if (q->w->type == T_Q4)
        k_quant_rows(x, nin, q->cols, a, m->qs + (size_t)g * (q->cols / 32) * 4);
    else if (q->w->type != T_I8)
        k_quant_fixed(x, nin, q->cols, q->w->si, a, m->qsum + 4 * g);
    else                                            // plain rows, one after the other
        for (int i = 0; i < nin; i++)
            k_quant_fixed(x + (size_t)i * q->cols, 1, q->cols, q->w->si,
                          a + (size_t)i * q->cols, m->qsum + 4 * g + i);
}

static void quant(Model *m, const Mat *w, const float *x, int nw, int cols)
{
    Quant q = { m, w, x, nw, cols };
    int groups = (nw + 3) / 4;
    double since = clock_s();
    if (nw <= 8)
        for (int g = 0; g < groups; g++)
            quant_item(&q, g, 0);
    else
        par(m, groups, quant_item, &q);
    spent(m, PART_MATRIX, since);
}

typedef struct { Model *m; const Mat *w; int nw, tile; float *y; } Mm;

static void mm_item(void *arg, int item, int worker)
{
    (void)worker;
    Mm *j = arg;
    Model *m = j->m;
    const Mat *w = j->w;
    int nblk = w->cols / 32, groups = w->rows / 4;
    int first = item * j->tile, last = first + j->tile < groups ? first + j->tile : groups;
    float out[16];
    for (int wg = 0; 4 * wg < j->nw; wg++) {
        int nin = j->nw - 4 * wg < 4 ? j->nw - 4 * wg : 4;
        const int8_t *a = m->qa + (size_t)4 * wg * w->cols;
        const float *sa = m->qs + (size_t)wg * nblk * 4;
        for (int g = first; g < last; g++) {
            const uint8_t *base = w->w + (size_t)g * nblk * 72;
            float *y = j->y + (size_t)4 * wg * w->rows + 4 * g;
            k_q4_gemm(nblk, base, (const float16 *)(base + (size_t)nblk * 64), a, sa, nin,
                      nin == 1 ? y : out, m->prefetch);
            if (nin > 1)
                for (int i = 0; i < nin; i++)
                    memcpy(y + (size_t)i * w->rows, out + 4 * i, 16);
        }
    }
}

#define PIECE 512               // most groups of 4 rows in one piece of N4 or N2

// whole numbers for a piece of rows, then the ranges
static void fixed_item(void *arg, int item, int worker)
{
    (void)worker;
    Mm *j = arg;
    Model *m = j->m;
    const Mat *w = j->w;
    int nblk = w->cols / 64, groups = w->rows / 4;
    int first = item * j->tile, last = first + j->tile < groups ? first + j->tile : groups;
    int four = w->type == T_N4;
    size_t group = (size_t)nblk * (four ? 128 : 64);
    int32_t acc[4][4 * PIECE], out[16];
    for (int wg = 0; 4 * wg < j->nw; wg++) {
        int nin = j->nw - 4 * wg < 4 ? j->nw - 4 * wg : 4;
        const int8_t *a = m->qa + (size_t)4 * wg * w->cols;
        for (int g = first; g < last; g++) {
            (four ? k_n4_gemm : k_n2_gemm)(nblk, w->w + (size_t)g * group, a, nin, out, m->prefetch);
            for (int i = 0; i < nin; i++)
                memcpy(acc[i] + 4 * (g - first), out + 4 * i, 16);
        }
        for (int i = 0; i < nin; i++)
            k_fixed_out(acc[i], (four ? 8 : 2) * m->qsum[4 * wg + i], w->f + 4 * first, w->so,
                        j->y + (size_t)(4 * wg + i) * w->rows + 4 * first, 4 * (last - first));
    }
}

// the phone model's int8 matrices: 64 rows at a time for all words
static void bytes_item(void *arg, int item, int worker)
{
    (void)worker;
    Mm *j = arg;
    const Mat *w = j->w;
    int first = item * j->tile, rows = w->rows - first < j->tile ? w->rows - first : j->tile;
    for (int t = 0; t < j->nw; t++) {
        float *y = j->y + (size_t)t * w->rows + first;
        k_q8_rows(rows, w->cols, (const int8_t *)w->w + (size_t)first * w->cols, w->f + first,
                  j->m->qa + (size_t)t * w->cols, w->si, y);
        k_fixed_round(y, rows, w->so);
    }
}

// y[nw][rows] = w * (the rows quantized last)
static void mm(Model *m, const Mat *w, int nw, float *y)
{
    item_fn fn = mm_item;
    int groups = w->rows / 4;
    double since = clock_s(), bytes = mat_bytes(w);
    // small pieces taken from a shared counter, in address order: a core that
    // is busy with something else takes fewer of them
    int per = (int)(m->tile / (long)(bytes / groups)), share = groups / (16 * m->threads);
    if (per > share)
        per = share;
    if (per < 1)
        per = 1;
    int items = (groups + per - 1) / per;
    if (w->type == T_I8) {
        fn = bytes_item;
        per = 64;
        items = (w->rows + per - 1) / per;
    } else if (w->type != T_Q4) {
        fn = fixed_item;
        if (per > PIECE)
            per = PIECE;
        items = (groups + per - 1) / per;
    }
    Mm j = { m, w, nw, per, y };
    if (nw > RAM_WORDS) {
        par(m, items, fn, &j);
    } else {            // few words: the RAM sets the speed
        par_ram(m, items, fn, &j);
        if (bytes >= 1e6) {             // small ones are not a measure
            m->ram_sec += clock_s() - since;
            m->ram_bytes += bytes;
        }
    }
    spent(m, PART_MATRIX, since);
    if (m->debug) {
        if (m->in_helper) {
            m->st.helper_bytes += bytes;
            m->st.helper_matrix_s += clock_s() - since;
        } else {
            m->st.matrix_bytes += bytes;
        }
    }
}

// ---- small steps ----
static void norm(float *y, const float *x, const float *w, float eps, int n)
{
    float r = k_rms(x, n);
    k_scale_mul(y, x, w, 1.0f / sqrtf(r * r + eps), n);
}

typedef struct { float *y; const float *gate, *up; int nw, n, step; } Gelu;

static void gelu_item(void *arg, int i, int worker)
{
    (void)worker;
    Gelu *g = arg;
    int total = g->nw * g->n, at = i * g->step, len = total - at < g->step ? total - at : g->step;
    k_gelu_mul(g->y + at, g->gate + at, g->up + at, len);
}

static void gelu(Model *m, float *y, const float *gate, const float *up, int nw, int n)
{
    Gelu g = { y, gate, up, nw, n, 2048 };
    par(m, (nw * n + g.step - 1) / g.step, gelu_item, &g);
}

static void rope_table(int pos, float theta_scale, const float *factor, int half, float *cs, float *sn)
{
    float theta = (float)pos;
    for (int i = 0; i < half; i++) {
        float a = factor ? theta / factor[i] : theta;
        cs[i] = cosf(a);
        sn[i] = sinf(a);
        theta *= theta_scale;
    }
}

// ---- attention ----
// The keys and values of a long chat are much larger than the caches. So a piece
// of work is some words and some heads, and it walks the memory in small steps:
// each step of keys (and values) is used by all of them before the next one.
// The steps begin at fixed places, so a word gets the same numbers, bit for bit,
// whatever it is computed with.
typedef struct {
    Model *m;
    const Kv *kv;
    int nw, nh, tw, th;         // tw words and th heads (of one key/value head) in one piece of work
    const int *lo, *hi;         // key positions of every word
    float *o;
} Att;

enum { LEAVE, WHOLE, EXACT };

// y[nh][d] += the values v of n keys, times their softmax weights f (one row
// per head, `row` apart), value scales sv and, for the low halves, 1/254.
static void values_exact(float *y, int d, int nh, const int8_t *v, const float *f, size_t row,
                         const float *sv, int low, int n)
{
    float w[4 * (ATT_BYTES / 64)];
    for (int k = 0; k < nh; k++, f += row) {
        for (int i = 0; i < n; i++)
            w[4 * i + k] = f[i] * sv[i];
        for (int i = 0; low && i < n; i++)
            w[4 * i + k] *= 1.0f / 254.0f;
    }
    k_add_heads(y, d, nh, v, 2 * d, w, n, d);
}

// The same with the weights in whole numbers, one scale per head. The kernel
// takes keys in fours: the first `off` and the last places up to a multiple of
// 4 get weight 0. v and sv begin at the four of the first key.
static void values_whole(float *y, int d, int nh, const int8_t *v, const float *f, size_t row,
                         const float *sv, int low, int off, int n)
{
    int four = (off + n + 3) & ~3;
    int8_t w[4 * (ATT_BYTES / 64)];
    float scale[4], g[ATT_BYTES / 64];
    for (int k = 0; k < nh; k++, f += row) {
        memset(g, 0, 4 * sizeof *g);
        memset(g + four - 4, 0, 4 * sizeof *g);
        for (int i = 0; i < n; i++)
            g[off + i] = f[i] * sv[off + i];
        scale[k] = k_mix_round(g, low ? 1.0f / 254.0f : 1.0f, four, w + 4 * k);
    }
    k_mix_heads(y, d, nh, v, 2 * d, w, scale, four, d);
}

static void att_item(void *arg, int item, int worker)
{
    Att *a = arg;
    Model *m = a->m;
    const Kv *kv = a->kv;
    int heads = (a->nh + a->th - 1) / a->th;
    int t0 = item / heads * a->tw, h0 = item % heads * a->th;
    const KvHead *mem = &kv->head[h0 / (a->nh / kv->heads)];
    int nt = a->nw - t0 < a->tw ? a->nw - t0 : a->tw;
    int nh = a->nh - h0 < a->th ? a->nh - h0 : a->th;
    int d = kv->d, step = ATT_BYTES / d, nq = a->nh * d;
    int first = a->hi[t0], last = 0, longest = 0;
    for (int t = t0; t < t0 + nt; t++) {
        int n = a->hi[t] - a->lo[t];
        first = a->lo[t] < first ? a->lo[t] : first;
        last = a->hi[t] > last ? a->hi[t] : last;
        longest = n > longest ? n : longest;
        memset(a->o + (size_t)t * nq + (size_t)h0 * d, 0, (size_t)nh * d * 4);
    }
    // one row of weights per word and head: weight[((t-t0)*nh + h) * longest + position - lo]
    float *weight = m->att_f[worker];
    size_t row = longest;

    // scores, from the keys
    for (int c = first - first % step; c < last; c += step) {
        for (int t = t0; t < t0 + nt; t++) {
            int from = c > a->lo[t] ? c : a->lo[t];
            int n = (c + step < a->hi[t] ? c + step : a->hi[t]) - from;
            if (n <= 0)
                continue;
            int slot = kv->sliding ? from % RING : from;    // no wrap inside a step
            const int8_t *q = m->qq + 2 * (size_t)t * nq + (size_t)h0 * d;
            int32_t s[ATT_HEADS * (ATT_BYTES / 64)], l[ATT_HEADS * (ATT_BYTES / 64)];
            k_attn_scores(q, nh, mem->k + (size_t)slot * d, d, n, d, s);
            k_attn_scores(q + nq, nh, mem->k + (size_t)slot * d, d, n, d, l);
            for (int h = 0; h < nh; h++) {
                float sq = m->sq[t * a->nh + h0 + h] * (1.0f / 254.0f);
                float *f = weight + (size_t)((t - t0) * nh + h) * row + (from - a->lo[t]);
                for (int i = 0; i < n; i++)
                    f[i] = (float)(254 * s[h * n + i] + l[h * n + i]) * (sq * mem->sk[slot + i]);
            }
        }
    }
    for (int t = t0; t < t0 + nt; t++) {
        int n = a->hi[t] - a->lo[t];
        for (int h = 0; h < nh && n > 0; h++)
            k_softmax(weight + (size_t)((t - t0) * nh + h) * row, n);
    }
    // The values: the weights of 4 heads side by side, so that one walk over
    // the values serves them all. The order of the sums: all high parts, then
    // all low parts; a range that wraps around in its ring counts as two.
    int wraps = 0;
    for (int t = t0; t < t0 + nt; t++)
        wraps |= kv->sliding && a->lo[t] / RING != (a->hi[t] - 1) / RING;
    for (int pass = 0; pass < 2 + 2 * wraps; pass++) {
        int low = pass & 1, after = pass >> 1;          // after the wrap
        for (int c = first - first % step; c < last; c += step)
            for (int t = t0; t < t0 + nt; t++) {
                int begin = a->lo[t], end = a->hi[t];
                if (kv->sliding) {
                    int wrap = (begin / RING + 1) * RING;
                    begin = after && wrap > begin ? wrap : begin;
                    end = !after && wrap < end ? wrap : end;
                } else if (after) {
                    continue;
                }
                int from = c > begin ? c : begin;
                int n = (c + step < end ? c + step : end) - from;
                if (n <= 0)
                    continue;
                int slot = kv->sliding ? from % RING : from;    // RING and steps: fours
                int off = slot % 4;
                float least = low && !m->phone ? ATT_LOW : ATT_TINY;    // for WHOLE
                const int8_t *v = mem->v + (size_t)2 * slot * d + (low ? d : 0);
                for (int h = 0; h < nh; h += 4) {
                    int four = nh - h < 4 ? nh - h : 4;
                    const float *f = weight + (size_t)((t - t0) * nh + h) * row + (from - a->lo[t]);
                    float *y = a->o + (size_t)t * nq + (size_t)(h0 + h) * d;
                    // Decided per pair of heads, not per four: a piece may have
                    // only 2 heads, and a word must get the same numbers, bit for
                    // bit, whatever it is computed with. h0 is even.
                    int what[2] = { EXACT, EXACT };
                    for (int k = 0; k < four && !m->att_floats; k += 2) {
                        float top = k_top_of(f + (size_t)k * row, n);
                        if (k + 1 < four) {
                            float other = k_top_of(f + (size_t)(k + 1) * row, n);
                            top = other > top ? other : top;
                        }
                        what[k / 2] = top >= ATT_BIG ? EXACT : top >= least ? WHOLE : LEAVE;
                    }
                    // two pairs that go the same way share one walk over the values
                    for (int k = 0, nk; k < four; k += nk) {
                        nk = four > 2 && what[0] == what[1] ? four : four - k < 2 ? four - k : 2;
                        if (what[k / 2] == EXACT)
                            values_exact(y + (size_t)k * d, d, nk, v, f + (size_t)k * row, row,
                                         mem->sv + slot, low, n);
                        else if (what[k / 2] == WHOLE)
                            values_whole(y + (size_t)k * d, d, nk, v - (size_t)2 * off * d,
                                         f + (size_t)k * row, row, mem->sv + slot - off, low, off, n);
                    }
                }
            }
    }
    const float *more = kv->l->even_v.more + (size_t)(mem - kv->head) * d;
    for (int t = t0; t < t0 + nt; t++)
        for (int h = h0; h < h0 + nh; h++) {
            float *y = a->o + (size_t)t * nq + (size_t)h * d;
            k_scale_mul(y, y, more, 1.0f, d);
        }
}

static void attention(Model *m, const Kv *kv, int nw, int nh, const int *lo, const int *hi, float *o)
{
    double since = clock_s();
    Att a = { m, kv, nw, nh, 0, nh / kv->heads, lo, hi, o };
    // Many words: pieces of some words with all heads. Fewer words than threads:
    // one word with two heads (the values of 4 heads at once are cheapest).
    a.tw = nw < m->threads ? 1 : (nw + 2 * m->threads - 1) / (2 * m->threads);
    if (a.tw > ATT_WORDS)
        a.tw = ATT_WORDS;
    if (nw < m->threads && m->threads > 1 && a.th > 2)
        a.th = 2;
    par(m, ((nw + a.tw - 1) / a.tw) * ((nh + a.th - 1) / a.th), att_item, &a);
    spent(m, PART_ATTENTION, since);
}

// ---- one layer for nw words ----
typedef struct { float cs[128], sn[128], cf[256], sf[256]; } Rope;

// x[nw][width] is the input and becomes the output. own: chat memory to write
// (NULL: read `seen`). rope: one table per word. ple: per-layer input or NULL.
static void layer_run(Model *m, const Layer *l, float *x, int nw, const Rope *rope,
                      int nhead, int width, Kv *own, int pos0, const Kv *seen,
                      const int *lo, const int *hi, const float *ple, size_t ple_stride)
{
    int d = l->d, nq = nhead * d;
    float eps = m->h->eps;
    const Kv *kv = own ? own : seen;
    const Even *even_k = &kv->l->even_k, *even_v = &kv->l->even_v;
    for (int t = 0; t < nw; t++)
        norm(m->t1 + (size_t)t * width, x + (size_t)t * width, l->attn_norm, eps, width);
    quant(m, &l->q, m->t1, nw, width);
    mm(m, &l->q, nw, m->qr);
    if (own) {
        mm(m, &l->k, nw, m->kr);        // one key per key/value head
        mm(m, &l->v, nw, m->vr);
    }
    for (int t = 0; t < nw; t++) {
        const float *cs = l->sliding ? rope[t].cs : rope[t].cf;
        const float *sn = l->sliding ? rope[t].sn : rope[t].sf;
        for (int h = 0; h < nhead; h++) {
            float *q = m->qr + (size_t)t * nq + (size_t)h * d;
            norm(q, q, l->q_norm, eps, d);
            k_rope(q, cs, sn, d);
            k_scale_mul(q, q, even_k->more + (size_t)(h / (nhead / kv->heads)) * d, 1.0f, d);
            int8_t *qi = m->qq + 2 * (size_t)t * nq + (size_t)h * d;     // all hi, then all lo
            m->sq[t * nhead + h] = quant2(q, d, qi, qi + nq);
        }
        for (int h = 0; own && h < own->heads; h++) {
            KvHead *mem = &own->head[h];
            int slot = own->sliding ? (pos0 + t) % RING : pos0 + t;
            size_t at = ((size_t)t * own->heads + h) * d;
            float *k = m->kr + at, *v = m->vr + at;
            norm(k, k, l->k_norm, eps, d);
            k_rope(k, cs, sn, d);
            k_scale_mul(k, k, even_k->less + (size_t)h * d, 1.0f, d);
            mem->sk[slot] = k_quant_vec(k, d, mem->k + (size_t)slot * d);
            float r = k_rms(v, d);
            k_scale_mul(v, v, even_v->less + (size_t)h * d, 1.0f, d);
            int8_t *vq = mem->v + (size_t)2 * slot * d;
            mem->sv[slot] = quant2(v, d, vq, vq + d) / sqrtf(r * r + eps);
        }
    }
    attention(m, kv, nw, nhead, lo, hi, m->o);

    quant(m, &l->o, m->o, nw, nq);
    mm(m, &l->o, nw, m->t1);
    for (int t = 0; t < nw; t++) {
        float *y = m->t1 + (size_t)t * width, *xt = x + (size_t)t * width;
        norm(y, y, l->post_attn, eps, width);
        k_add(xt, y, width);
        norm(y, xt, l->ffn_norm, eps, width);
    }
    int nff = l->gate.rows;
    quant(m, &l->gate, m->t1, nw, width);
    mm(m, &l->gate, nw, m->t2);
    mm(m, &l->up, nw, m->t3);
    gelu(m, m->t2, m->t2, m->t3, nw, nff);
    quant(m, &l->down, m->t2, nw, nff);
    mm(m, &l->down, nw, m->t1);
    for (int t = 0; t < nw; t++) {
        float *y = m->t1 + (size_t)t * width;
        norm(y, y, l->post_ffw, eps, width);
        k_add(x + (size_t)t * width, y, width);
    }
    if (ple) {
        int np = m->n_ple;
        quant(m, &l->ig, x, nw, width);
        mm(m, &l->ig, nw, m->t4);
        for (int t = 0; t < nw; t++)
            k_gelu_mul(m->t4 + (size_t)t * np, m->t4 + (size_t)t * np, ple + t * ple_stride, np);
        quant(m, &l->proj, m->t4, nw, np);
        mm(m, &l->proj, nw, m->t1);
        for (int t = 0; t < nw; t++) {
            float *y = m->t1 + (size_t)t * width;
            norm(y, y, l->post_norm, eps, width);
            k_add(x + (size_t)t * width, y, width);
        }
    }
    for (size_t i = 0; i < (size_t)nw * width; i++)
        x[i] *= l->scale;
}

// ---- the two lookup tables in the source file ----
static void table_read(Model *m, void *p, size_t bytes, uint64_t off)
{
    if (m->debug)
        m->st.pread_bytes += (long)bytes;
    if (pread(m->gguf, p, bytes, (off_t)off) != (ssize_t)bytes) {
        fprintf(stderr, "sme: cannot read the word table: %s\n", strerror(errno));
        exit(1);
    }
}

// Row id of the word table (ple = 0, n = width) or the per-layer table. Phone:
// 2 or 4 bits, one scale per word or one per 256 values of it.
static void phone_row(Model *m, int ple, int id, float *y, int n)
{
    uint8_t buf[MAX_LAYER * 128];
    float scale[MAX_LAYER];
    size_t bytes = ple ? n / 2 : n / 4, scales = ple ? n / 256 : 1;
    table_read(m, buf, bytes, (ple ? m->h->ple_off : m->h->emb_off) + (uint64_t)id * bytes);
    table_read(m, scale, 4 * scales,
               (ple ? m->ple_scales : m->emb_scales) + (uint64_t)id * 4 * scales);
    if (ple)
        for (int i = 0; i < n; i++)
            y[i] = scale[i / 256] * (float)((buf[i / 2] >> (4 * (i % 2)) & 15) - 8);
    else
        for (int i = 0; i < n; i++)
            y[i] = scale[0] * (float)((buf[i / 4] >> (2 * (i % 4)) & 3) - 2);
}

static void table_row(Model *m, int ple, int id, float *y, int n)
{
    if (m->phone) {
        phone_row(m, ple, id, y, n);
        return;
    }
    uint8_t buf[35 * 210 + 64 * 210];
    size_t bytes = (size_t)(n / 256) * 210;
    uint64_t off = ple ? m->h->ple_off : m->h->emb_off;
    if (bytes > sizeof buf)
        exit(1);
    table_read(m, buf, bytes, off + (uint64_t)id * bytes);
    q6k_row(buf, y, n);
}

// the scaled word vector
static Entry *entry_of(Model *m, int id)
{
    Entry *e = &m->cache[id % CACHE];
    if (e->id != id) {
        table_row(m, 0, id, e->emb, m->width);
        float s = sqrtf((float)m->width);
        for (int i = 0; i < m->width; i++)
            e->emb[i] *= s;
        e->id = id;
        e->has_ple = 0;
    }
    return e;
}

typedef struct { Model *m; int n; const int8_t *a; const float *sa; float *y; } Proj;    // a: hi, lo per word

static void proj_item(void *arg, int item, int worker)
{
    (void)worker;
    Proj *p = arg;
    const Rows *w = &p->m->ple_proj;
    int first = item * 128, rows = w->rows - first < 128 ? w->rows - first : 128;
    const int8_t *part = w->w + (size_t)first * w->cols;
    float low[128];
    for (int t = 0; t < p->n; t++) {
        const int8_t *a = p->a + (size_t)2 * t * w->cols;
        float *y = p->y + (size_t)t * w->rows + first;
        k_q8_rows(rows, w->cols, part, w->s + first, a, p->sa[t], y);
        k_q8_rows(rows, w->cols, part, w->s + first, a + w->cols, p->sa[t] * (1.0f / 254.0f), low);
        k_add(y, low, rows);
    }
}

// word vectors into x, per-layer inputs into m->ple (all layers of every word)
static void embed_words(Model *m, const int *words, int nw, float *x)
{
    int width = m->width, np = m->n_ple, all = m->n_layer * np;
    int todo[BATCH], n = 0;
    float sa[BATCH];
    float *proj = m->t2;
    for (int t = 0; t < nw; t++) {
        Entry *e = entry_of(m, words[t]);
        memcpy(x + (size_t)t * width, e->emb, width * 4);
        if (e->has_ple) {
            memcpy(m->ple + (size_t)t * all, e->ple, all * 4);
        } else {
            int8_t *a = m->qa + (size_t)2 * n * width;
            sa[n] = quant2(e->emb, width, a, a + width);
            todo[n++] = t;
        }
    }
    if (!n)
        return;
    Proj p = { m, n, m->qa, sa, proj };
    par(m, (all + 127) / 128, proj_item, &p);
    float raw_scale = sqrtf((float)np) / sqrtf(2.0f), norm_scale = 1.0f / sqrtf(2.0f);
    float eps = m->h->eps * (float)width;
    float raw[MAX_LAYER * 256];
    for (int i = 0; i < n; i++) {
        int t = todo[i];
        float *out = m->ple + (size_t)t * all;
        table_row(m, 1, words[t], raw, all);
        for (int l = 0; l < m->n_layer; l++) {
            float *y = proj + (size_t)i * all + (size_t)l * np;
            norm(y, y, m->ple_norm, eps, np);
            for (int j = 0; j < np; j++)
                out[l * np + j] = y[j] * norm_scale + raw[l * np + j] * raw_scale;
        }
        Entry *e = &m->cache[words[t] % CACHE];
        if (e->id == words[t]) {
            memcpy(e->ple, out, all * 4);
            e->has_ple = 1;
        }
    }
}

static void embed(Model *m, const int *words, int nw, float *x)
{
    double since = clock_s();
    embed_words(m, words, nw, x);
    spent(m, PART_WORDS, since);
}

// ---- chat memory ----
static void kv_room(Kv *kv, int need, int max)
{
    if (kv->sliding)
        need = max + BATCH < RING ? max + BATCH : RING;
    if (need <= kv->cap)
        return;
    int cap = kv->sliding ? need : (need + GROW - 1) / GROW * GROW;
    cap = (cap + 3) & ~3;       // attention reads the values in fours
    int d = kv->d;
    for (int h = 0; h < kv->heads; h++) {
        KvHead *mem = &kv->head[h];
        mem->k = realloc(mem->k, (size_t)cap * d);
        mem->v = realloc(mem->v, (size_t)cap * 2 * d);
        mem->sk = realloc(mem->sk, (size_t)cap * 4);
        mem->sv = realloc(mem->sv, (size_t)cap * 4);
        if (!mem->k || !mem->v || !mem->sk || !mem->sv) {
            fprintf(stderr, "sme: no memory for the chat\n");
            exit(1);
        }
    }
    kv->cap = cap;
}

Ctx *ctx_new(Model *m, int max_words)
{
    if (m->moe) {
        Ctx *e = calloc(1, sizeof *e);
        e->m = m;
        e->max = max_words;
        return e;
    }
    Ctx *c = calloc(1, sizeof *c);
    c->m = m;
    c->max = max_words;
    c->words = malloc((size_t)(max_words + BATCH) * sizeof *c->words);
    for (int l = 0; l < m->n_own; l++) {
        c->kv[l].d = m->layer[l].d;
        c->kv[l].sliding = m->layer[l].sliding;
        c->kv[l].heads = m->n_kv;
        c->kv[l].l = &m->layer[l];
    }
    if (max_words + BATCH > m->att_cap) {
        m->att_cap = max_words + BATCH;
        for (int i = 0; i < m->scratch; i++) {
            free(m->att_f[i]);
            m->att_f[i] = xmalloc((size_t)ATT_WORDS * ATT_HEADS * m->att_cap * 4);
        }
    }
    return c;
}

static int moe_len(const Ctx *c);
static MoeCtx *moe_chat(Ctx *c);
int ctx_len(const Ctx *c) { return c->m->moe ? moe_len(c) : c->len; }
const int *ctx_words(const Ctx *c)
{
    if (c->m->moe)
        return c->moe ? moe_ctx_words(c->moe) : NULL;
    return c->words;
}

static int oldest(const Ctx *c) { return c->hi - RING > c->lo ? c->hi - RING : c->lo; }

int ctx_top(const Ctx *c) { return c->top; }

int ctx_keeps(const Ctx *c, int n)
{
    if (c->m->moe)
        return c->moe ? moe_ctx_keeps(c->moe, n) : 0;
    if (n > c->len)
        n = c->len;
    int need = n - (int)c->m->h->window + 1;
    if (need < 0)
        need = 0;
    return need < oldest(c) ? 0 : n;
}

int ctx_rewind(Ctx *c, int n)
{
    if (c->m->moe)
        return c->moe ? moe_ctx_rewind(c->moe, n) : 0;
    n = ctx_keeps(c, n);
    if (!n)
        c->len = c->hi = c->lo = c->begin = 0;
    else
        c->len = n;
    return n;
}

void ctx_drop(Ctx *c)
{
    if (c->m->moe) {
        if (c->moe) {
            moe_ctx_drop(c->moe);
            free(c->moe);
            c->moe = NULL;
        }
        c->top = 0;
        return;
    }
    for (int l = 0; l < c->m->n_own; l++) {
        Kv *kv = &c->kv[l];
        for (int h = 0; h < kv->heads; h++) {
            free(kv->head[h].k);
            free(kv->head[h].v);
            free(kv->head[h].sk);
            free(kv->head[h].sv);
            kv->head[h] = (KvHead){ 0 };
        }
        kv->cap = 0;
    }
    c->len = c->hi = c->lo = c->top = c->begin = 0;
}

void ctx_again(Ctx *c, int n) { c->len = n; }

// ---- one pass ----
int model_forward(Ctx *c, const int *words, int nw, const uint8_t *want, float *h)
{
    if (c->m->moe) {
        c->m->quiet = 0;
        if (moe_forward(moe_chat(c), words, nw, want, h))
            return 1;
        if (moe_len(c) > c->top)
            c->top = moe_len(c);
        return 0;
    }
    Model *m = c->m;
    int width = m->width, pos0 = c->len, window = (int)m->h->window;
    int all = m->n_layer * m->n_ple;
    static Rope rope[BATCH];
    int lo_s[BATCH], lo_f[BATCH], hi[BATCH];
    if (nw <= 0 || nw > BATCH || pos0 + nw > c->max + BATCH)
        return 0;
    for (int l = 0; l < m->n_own; l++)
        kv_room(&c->kv[l], pos0 + nw, c->max);
    embed(m, words, nw, m->x);
    for (int t = 0; t < nw; t++) {
        int p = pos0 + t;
        if (p < c->begin && c->words[p] != words[t])
            c->begin = 0;               // another beginning is read over it
        c->words[p] = words[t];
        lo_s[t] = p - window + 1 > 0 ? p - window + 1 : 0;
        lo_f[t] = 0;
        hi[t] = p + 1;
        rope_table(p, m->theta_s, NULL, (int)m->h->d_sliding / 2, rope[t].cs, rope[t].sn);
        rope_table(p, m->theta_f, m->rope_full, (int)m->h->d_full / 2, rope[t].cf, rope[t].sf);
    }
    int n = nw, dump = m->states != NULL;     // then all words go through all layers
    if (dump)
        fwrite(m->x, 4, (size_t)nw * width, m->states);
    for (int l = 0; l < m->n_layer; l++) {
        const Layer *y = &m->layer[l];
        if (l == m->n_own && !dump) {   // from here only words whose output is asked
            n = 0;
            for (int t = 0; want && t < nw; t++) {
                if (!want[t])
                    continue;
                if (n != t) {
                    memcpy(m->x + (size_t)n * width, m->x + (size_t)t * width, width * 4);
                    memcpy(m->ple + (size_t)n * all, m->ple + (size_t)t * all, all * 4);
                    rope[n] = rope[t];
                    lo_s[n] = lo_s[t];
                    lo_f[n] = lo_f[t];
                    hi[n] = hi[t];
                }
                n++;
            }
            if (!n)
                break;
        }
        // shared layers read the last own layer of their kind
        Kv *own = l < m->n_own ? &c->kv[l] : NULL;
        const Kv *seen = own ? NULL : &c->kv[m->n_own - (y->sliding ? 2 : 1)];
        double since = m->debug ? clock_s() : 0;
        layer_run(m, y, m->x, n, rope, m->n_head, width, own, pos0, seen,
                  y->sliding ? lo_s : lo_f, hi, m->ple + (size_t)l * m->n_ple, all);
        if (m->debug)
            m->st.layer_s[m->phase][l] += clock_s() - since;
        if (dump)
            fwrite(m->x, 4, (size_t)nw * width, m->states);
    }
    if (dump) {
        for (int t = 0; t < nw; t++) {
            norm(m->t1 + (size_t)t * width, m->x + (size_t)t * width, m->out_norm, m->h->eps, width);
            fwrite(m->t1 + (size_t)t * width, 4, width, m->states);
        }
        fclose(m->states);
        m->states = NULL;
    }
    if (n) {
        int k = 0;
        for (int t = 0; t < n; t++) {
            // if nothing was left out (no shared layers) pick the wanted rows
            if (n == nw && (m->n_own == m->n_layer || dump) && !(want && want[t]))
                continue;
            norm(h + (size_t)k++ * width, m->x + (size_t)t * width, m->out_norm, m->h->eps, width);
        }
    }
    c->len += nw;
    if (c->len > c->hi)
        c->hi = c->len;
    if (c->len > c->top)
        c->top = c->len;
    return 0;
}

// ---- output list ----
// Two ways. Full: every row of the int8 list, then the best words again, finer.
// Sketch: signs (55 MB, E4B 90) and 32 main directions rank all words, the best ones
// are then scored exactly from the int8 list.
typedef struct { Model *m; float *y; } Scores;

// a few rows for every state, then the next rows: the list is read once
static void out_item(void *arg, int item, int worker)
{
    (void)worker;
    Scores *o = arg;
    Model *m = o->m;
    int first = item * OUT_ITEM, end = m->vocab - first < OUT_ITEM ? m->vocab : first + OUT_ITEM;
    for (int r = first; r < end; r += 128) {
        int rows = end - r < 128 ? end - r : 128;
        for (int t = 0; t < m->nh && m->phone; t++) {
            int32_t sum[128];
            long stride = m->width / 4;
            k_n2_rows(rows, stride, (const uint8_t *)m->out.w + (size_t)r * stride,
                      m->hi + (size_t)t * m->width, m->width, sum);
            float *y = o->y + (size_t)t * m->vocab + r;
            for (int i = 0; i < rows; i++)
                y[i] = (float)(sum[i] - 2 * m->sum_hi[t]) * (m->out.s[r + i] * m->hs[t]);
        }
        for (int t = 0; t < m->nh && !m->phone; t++)
            k_q8_rows(rows, m->width, m->out.w + (size_t)r * m->width, m->out.s + r,
                      m->hi + (size_t)t * m->width, m->hs[t], o->y + (size_t)t * m->vocab + r);
    }
}

// what the list needs from one state: its tables and its part along the basis
static void sketch_state(void *arg, int t, int worker)
{
    (void)worker;
    Model *m = arg;
    int width = m->width;
    float rest[K_MAX_WIDTH], along[SK_DIM];
    const float *h = m->ph + (size_t)t * width;
    memcpy(rest, h, width * 4);
    for (int d = 0; d < SK_DIM; d++) {
        const float *u = m->sk_basis + (size_t)d * width;
        double sum = 0;
        for (int i = 0; i < width; i++)
            sum += (double)u[i] * h[i];
        along[d] = (float)sum;
        for (int i = 0; i < width; i++)
            rest[i] -= along[d] * u[i];
    }
    k_turn(rest, m->sk_sign, m->sk_sign + width, width / 512);
    m->up_s[t] = k_quant_vec(along, SK_DIM, m->up + t * SK_DIM);
    // one scale for all places; every place is shifted to start at 0
    float max = 0, off = 0;
    int places = m->places, most = K_ENTRY(places);
    for (int j = 0; j < places; j++) {
        const float *x = rest + 4 * j;
        float sum = fabsf(x[0]) + fabsf(x[1]) + fabsf(x[2]) + fabsf(x[3]);
        max = sum > max ? sum : max;
        off += sum;
    }
    float scale = max > 0 ? (float)most / (2 * max) : 0;
    uint8_t *tab = m->sk_tab + (size_t)t * places * 16;
    for (int j = 0; j < places; j++) {
        const float *x = rest + 4 * j;
        float shift = fabsf(x[0]) + fabsf(x[1]) + fabsf(x[2]) + fabsf(x[3]);
        for (int v = 0; v < 16; v++) {
            float sum = shift;
            for (int b = 0; b < 4; b++)
                sum += v >> b & 1 ? x[b] : -x[b];
            long q = lrintf(sum * scale);
            tab[16 * j + v] = q < 0 ? 0 : q > most ? most : (uint8_t)q;
        }
    }
    m->inv[t] = scale > 0 ? 1.0f / scale : 0;
    m->off[t] = off;
}

static void sketch_item(void *arg, int item, int worker)
{
    (void)worker;
    Model *m = arg;
    int groups = m->vocab / K_GROUP, first = item * SK_CHUNK;
    int ng = groups - first < SK_CHUNK ? groups - first : SK_CHUNK;
    uint16_t sum[STATES * SK_CHUNK * K_GROUP];
    k_sketch(ng, m->sk_bits + (size_t)first * m->places * 16, m->nh, m->sk_tab, sum, m->places);
    int w0 = first * K_GROUP, words = ng * K_GROUP;
    for (int t = 0; t < m->nh; t++) {
        float *y = m->all + (size_t)t * m->vocab + w0;
        const uint16_t *u = sum + (size_t)t * words;
        float inv = m->inv[t], off = m->off[t];
        for (int i = 0; i < words; i++)
            y[i] = m->sk_f[w0 + i] * ((float)u[i] * inv - off);
    }
    // the part along the basis: 4 words per call, up to 4 states each
    float sa[STATES], out[16];
    for (int t = 0; t < m->nh; t++)
        sa[t] = m->up_s[t];
    for (int g = w0 / 4; g < (w0 + words) / 4; g++) {
        const uint8_t *base = m->sk_p.w + (size_t)g * 72;
        for (int t0 = 0; t0 < m->nh; t0 += 4) {
            int nin = m->nh - t0 < 4 ? m->nh - t0 : 4;
            k_q4_gemm(1, base, (const float16 *)(base + 64), m->up + t0 * SK_DIM, sa + t0, nin,
                      out, m->prefetch);
            for (int i = 0; i < nin; i++) {
                float *y = m->all + (size_t)(t0 + i) * m->vocab + 4 * g;
                for (int r = 0; r < 4; r++)
                    y[r] += out[4 * i + r];
            }
        }
    }
}

void model_pass(Model *m, const float *h, int nh, int full)
{
    if (m->moe) {
        m->ph = h;
        m->nh = nh;
        m->full = full;
        m->have = 0;                    // state + 1 whose scores are computed
        return;
    }
    m->ph = h;
    m->nh = nh < STATES ? nh : STATES;
    m->full = full;
    m->have = 0;
    for (int t = 0; t < m->nh; t++) {
        int8_t *hi = m->hi + (size_t)t * m->width, *lo = m->lo + (size_t)t * m->width;
        m->hs[t] = quant2(h + (size_t)t * m->width, m->width, hi, lo);
        m->sum_hi[t] = m->sum_lo[t] = 0;
        for (int i = 0; i < m->width; i++) {
            m->sum_hi[t] += hi[i];
            m->sum_lo[t] += lo[i];
        }
    }
}

static int row_bytes(const Model *m) { return m->phone ? m->width / 4 : m->width; }

// the scores of all words, for all states of the pass, when first asked for
static void all_scores(Model *m)
{
    if (m->have)
        return;
    double since = clock_s();
    if (m->full) {
        Scores o = { m, m->all };
        par(m, (m->vocab + OUT_ITEM - 1) / OUT_ITEM, out_item, &o);
    } else {
        par(m, m->nh, sketch_state, m);
        par(m, (m->vocab / K_GROUP + SK_CHUNK - 1) / SK_CHUNK, sketch_item, m);
    }
    m->have = 1;
    spent(m, PART_SKETCH, since);
    if (m->debug) {
        // signs, main directions and sizes, or the whole list
        m->st.sketch_bytes += m->full ? (double)m->vocab * (row_bytes(m) + 4) :
            (double)m->vocab / K_GROUP * m->places * 16 + (double)m->sk_p.rows / 4 * 72 + 4.0 * m->vocab;
        m->st.sketch_s += clock_s() - since;
    }
}

// word "id" of the list times the low (low = 1) or high part of state t
static float list_word(const Model *m, int t, int id, int low)
{
    int width = m->width;
    const int8_t *x = (low ? m->lo : m->hi) + (size_t)t * width;
    float s = low ? m->hs[t] * (1.0f / 254.0f) : m->hs[t], y;
    if (m->phone) {
        long stride = width / 4;
        int32_t sum;
        k_n2_rows(1, stride, (const uint8_t *)m->out.w + (size_t)id * stride, x, width, &sum);
        return (float)(sum - 2 * (low ? m->sum_lo[t] : m->sum_hi[t])) * (m->out.s[id] * s);
    }
    k_q8_rows(1, width, m->out.w + (size_t)id * width, m->out.s + id, x, s, &y);
    return y;
}

static void exact(Model *m, int t, const int *id, int n, float *score)
{
    for (int i = 0; i < n; i++) {
        float high = list_word(m, t, id[i], 0);
        score[i] = high + list_word(m, t, id[i], 1);
    }
}

void model_exact(Model *m, int t, const int *id, int n, float *score)
{
    if (m->moe) {
        moe_score_words(m->moe, m->ph + (size_t)t * m->width, id, n, score);
        return;
    }
    double since = clock_s();
    exact(m, t, id, n, score);
    spent(m, PART_EXACT, since);
}

static int by_number(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

static void pick_best(Model *m, int t, const uint8_t *allow, Words *w)
{
    float *y = m->all + (size_t)t * m->vocab;
    const uint8_t *only = allow ? allow : m->listed;    // a forced form overrides the word list
    if (only)
        for (int i = 0; i < m->vocab; i++)
            if (!only[i])
                y[i] = -INFINITY;
    if (m->full) {
        // every word, the best ones finer
        int at[REFINE], n = k_best(y, m->vocab, REFINE, at);
        for (int i = 0; i < n; i++)
            if (y[at[i]] != -INFINITY)
                y[at[i]] += list_word(m, t, at[i], 1);
        w->n = 0;
        for (int i = 0; i < m->vocab; i++)
            if (y[i] != -INFINITY) {
                w->id[w->n] = i;
                w->score[w->n++] = y[i];
            }
        return;
    }
    int n = k_best(y, m->vocab, m->best, w->id);
    qsort(w->id, n, sizeof *w->id, by_number);      // address order, and ties as with all words
    w->n = 0;
    for (int i = 0; i < n; i++)
        if (y[w->id[i]] != -INFINITY)
            w->id[w->n++] = w->id[i];
    exact(m, t, w->id, w->n, w->score);
}

static void moe_pick(Model *m, int t, const uint8_t *allow, Words *w);
void model_pick(Model *m, int t, const uint8_t *allow, Words *w)
{
    if (m->moe) {
        moe_pick(m, t, allow, w);
        return;
    }
    all_scores(m);
    double since = clock_s();
    pick_best(m, t, allow, w);
    spent(m, PART_EXACT, since);
}

// ---- helper ----
typedef struct { Model *m; const Mat *w; float *y; } Ahead;

static void ahead_item(void *arg, int item, int worker)
{
    (void)worker;
    Ahead *a = arg;
    int nblk = a->w->cols / 32, groups = a->w->rows / 4;
    int first = item * 512, last = first + 512 < groups ? first + 512 : groups;
    for (int g = first; g < last; g++) {
        const uint8_t *base = a->w->w + (size_t)g * nblk * 72;
        k_q4_gemm(nblk, base, (const float16 *)(base + (size_t)nblk * 64), a->m->qa,
                  a->m->qs, 1, a->y + 4 * g, a->m->prefetch);
    }
}

static int draft(Ctx *c, int last, const float *h_prev, int n, int *guess,
                 int (*more)(void *, int, float), void *arg);

int model_draft(Ctx *c, int last, const float *h_prev, int n, int *guess,
                int (*more)(void *arg, int i, float sure), void *arg)
{
    Model *m = c->m;
    if (m->moe)
        return 0;
    double since = clock_s();
    m->in_helper = 1;
    int made = draft(c, last, h_prev, n, guess, more, arg);
    m->in_helper = 0;
    spent(m, PART_HELPER, since);
    return made;
}

// The best word of the helper's list. sure: its chance among the best ones.
static int best_guess(const Model *m, float *sure)
{
    enum { N = 8 };
    float v[N];
    int at = 0;
    for (int i = 0; i < N; i++)
        v[i] = -INFINITY;
    for (int i = 0; i < m->vocab; i++) {
        float x = m->scores[i];
        if (!(x > v[N - 1]) || (m->listed && !m->listed[i]))
            continue;
        int j = N - 1;
        for (; j > 0 && v[j - 1] < x; j--)
            v[j] = v[j - 1];
        v[j] = x;
        if (!j)
            at = i;
    }
    float sum = 0;
    for (int i = 0; i < N; i++)
        sum += expf(v[i] - v[0]);
    *sure = 1 / sum;
    return at;
}

static int draft(Ctx *c, int last, const float *h_prev, int n, int *guess,
                 int (*more)(void *, int, float), void *arg)
{
    Model *m = c->m;
    int width = m->width, aw = m->a_width, pos = c->len;
    if (pos < 1)
        return 0;
    static Rope rope;
    static float in[2 * 4096], h[4096];
    float cur[1024];
    int lo_s = pos - (int)m->h->window + 1 > 0 ? pos - (int)m->h->window + 1 : 0, lo_f = 0;
    rope_table(pos, m->theta_s, NULL, (int)m->h->d_sliding / 2, rope.cs, rope.sn);
    rope_table(pos, m->theta_f, m->a_rope, (int)m->h->d_full / 2, rope.cf, rope.sf);
    int word = last, made = 0;
    memcpy(h, h_prev, width * 4);
    while (made < n) {
        memcpy(in, entry_of(m, word)->emb, width * 4);
        memcpy(in + width, h, width * 4);
        quant(m, &m->a_pre, in, 1, 2 * width);
        mm(m, &m->a_pre, 1, cur);
        for (int l = 0; l < m->a_layer; l++) {
            const Layer *y = &m->a[l];
            const Kv *seen = &c->kv[m->n_own - (y->sliding ? 2 : 1)];
            layer_run(m, y, cur, 1, &rope, m->a_head, aw, NULL, 0, seen,
                      y->sliding ? &lo_s : &lo_f, &pos, NULL, 0);
        }
        norm(cur, cur, m->a_norm, m->h->eps, aw);
        quant(m, &m->a_out, cur, 1, aw);
        Ahead a = { m, &m->a_out, m->scores };
        double since = clock_s();
        par_ram(m, (m->a_out.rows / 4 + 511) / 512, ahead_item, &a);
        double bytes = (double)(m->a_out.rows / 4) * (m->a_out.cols / 32) * 72;
        m->ram_sec += clock_s() - since;
        m->ram_bytes += bytes;
        if (m->debug) {
            m->st.helper_bytes += bytes;
            m->st.helper_matrix_s += clock_s() - since;
        }
        float sure;
        word = best_guess(m, &sure);
        guess[made++] = word;
        if (more && !more(arg, made - 1, sure))
            break;
        if (made < n) {
            quant(m, &m->a_post, cur, 1, aw);
            mm(m, &m->a_post, 1, h);
        }
    }
    return made;
}

// ---- save and load ----
typedef struct { char magic[8]; uint32_t n, from; uint64_t model; } SaveHead;

static int kv_io(FILE *f, Kv *kv, int from, int n, int write)
{
    for (int p = from; p < n; p++) {
        int slot = kv->sliding ? p % RING : p;
        size_t size[4] = { (size_t)kv->d, (size_t)2 * kv->d, 4, 4 };
        for (int h = 0; h < kv->heads; h++) {
            KvHead *mem = &kv->head[h];
            void *part[4] = { mem->k + (size_t)slot * kv->d, mem->v + (size_t)2 * slot * kv->d,
                              mem->sk + slot, mem->sv + slot };
            for (int i = 0; i < 4; i++)
                if ((write ? fwrite(part[i], 1, size[i], f) : fread(part[i], 1, size[i], f)) != size[i])
                    return -1;
        }
    }
    return 0;
}

// Gemma: the chat as after its first n words; the rings must still allow that.
static int save_words(const Ctx *c, int n, const char *file)
{
    FILE *f = fopen(file, "wb");
    if (!f)
        return -1;
    int from = n - RING > oldest(c) ? n - RING : oldest(c);
    SaveHead h = { "SMECHT3", n, from, c->m->size };
    int bad = fwrite(&h, sizeof h, 1, f) != 1 || fwrite(c->words, 4, n, f) != (size_t)n;
    for (int l = 0; l < c->m->n_own && !bad; l++)
        bad = kv_io(f, (Kv *)&c->kv[l], c->kv[l].sliding ? from : 0, n, 1);
    return fclose(f) || bad ? -1 : 0;
}

int ctx_save(const Ctx *c, const char *file)
{
    if (c->m->moe)
        return c->moe ? moe_ctx_save(c->moe, moe_len(c), file) : -1;
    return save_words(c, c->len, file);
}

int ctx_load(Ctx *c, const char *file)
{
    if (c->m->moe) {
        if (moe_ctx_load(moe_chat(c), file))
            return -1;
        if (moe_len(c) > c->top)
            c->top = moe_len(c);
        return 0;
    }
    FILE *f = fopen(file, "rb");
    if (!f)
        return -1;
    SaveHead h;
    int bad = fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "SMECHT3", 8) ||
              h.model != c->m->size || h.n > (uint32_t)c->max || h.from > h.n ||
              h.n - h.from > RING;
    if (!bad) {
        c->len = c->hi = c->lo = c->begin = 0;
        bad = fread(c->words, 4, h.n, f) != h.n;
        for (int l = 0; l < c->m->n_own && !bad; l++) {
            kv_room(&c->kv[l], h.n, c->max);
            bad = kv_io(f, &c->kv[l], c->kv[l].sliding ? h.from : 0, h.n, 0);
        }
        if (!bad) {
            c->len = c->hi = h.n;
            c->lo = h.from;
            if (c->len > c->top)
                c->top = c->len;
        }
    }
    fclose(f);
    return bad ? -1 : 0;
}

// ---- the model with experts ----
// moe.c does the work; here are the calls of model.h for it. Its output list
// gives all words, and there is no helper.
static int moe_len(const Ctx *c) { return c->moe ? moe_ctx_len(c->moe) : 0; }

static MoeCtx *moe_chat(Ctx *c)
{
    if (!c->moe)
        c->moe = moe_ctx_new(c->m->moe, c->max);
    return c->moe;
}

static void moe_count(Model *m)
{
    MoeStats s;
    moe_stats(m->moe, &s);
    m->got.ram = s.in_ram;
    m->got.loads += s.loads;
    m->got.mb += s.bytes / 1e6;
    m->got.wait_s += s.wait_s;
    m->got_bytes += s.bytes;
}

static void moe_pick(Model *m, int t, const uint8_t *allow, Words *w)
{
    const uint8_t *only = allow ? allow : m->listed;
    if (!m->full && moe_sketch_best(m->moe, 0)) {
        if (!m->have) {                 // all states of the pass at once
            moe_sketch(m->moe, m->ph, m->nh);
            m->have = 1;
        }
        w->n = moe_sketch_pick(m->moe, t, only, w->id, w->score);
        return;
    }
    if (m->have != t + 1) {
        moe_scores(m->moe, m->ph + (size_t)t * m->width, m->all);
        m->have = t + 1;
    }
    w->n = 0;
    for (int i = 0; i < m->vocab; i++)
        if (!only || only[i]) {
            w->id[w->n] = i;
            w->score[w->n++] = m->all[i];
        }
}

static void moe_model_stats(Model *m, ModelStats *s)
{
    memset(s, 0, sizeof *s);
    double layers[2][MOE_LAYERS];
    moe_times(m->moe, NULL, &layers[0][0]);
    for (int w = 0; w < 2; w++)
        memcpy(s->layer_s[w], layers[w], sizeof s->layer_s[w]);
    moe_count(m);
    s->pread_bytes = (long)m->got_bytes;
    m->got_bytes = 0;
}

static void moe_model_info(const Model *m)
{
    const MoeHead *h = moe_head(m->moe);
    printf("layers %u (attention over all words in %d), width %u, words %u\n", h->n_layer,
           __builtin_popcountll(h->mla_mask), h->width, h->n_vocab);
    printf("experts: %u of %u per word in %u layers, %.2f MB each, %.2f GB in all\n", h->n_used,
           h->n_expert, h->n_layer - h->n_dense, 1327104 / 1e6,
           1327104.0 * h->n_expert * (h->n_layer - h->n_dense) / 1e9);
    printf("source %s\n", h->gguf);
}

static Model *moe_model_open(Model *m, const char *path)
{
    m->moe = moe_open(path);
    if (!m->moe)
        return NULL;
    m->width = moe_width(m->moe);
    m->vocab = moe_vocab(m->moe);
    m->n_layer = moe_head(m->moe)->n_layer;
    const void *block = moe_tok_block(m->moe);
    if (block)
        m->tok = tok_open(block);
    m->all = xmalloc((size_t)m->vocab * 4);
    m->room_mb = -1;
    return m;
}

int model_batch(const Model *m) { return m->moe ? LONG_WORDS : BATCH; }
int model_helper(const Model *m) { return !m->moe; }
int model_marks(const Model *m) { return m->moe != NULL; }

void model_stop_when(Model *m, int (*fn)(void *arg), void *arg)
{
    if (m->moe)
        moe_stop_when(m->moe, fn, arg);
}

void model_room(Model *m, long mb)
{
    if (!m->moe || mb < 0)
        return;
    int more = m->room_mb >= 0 && mb > m->room_mb;
    m->room_mb = mb;
    moe_room(m->moe, mb * 1000000);
    if (more && !m->quiet) {            // fill the new room in the background
        moe_warm(m->moe);
        m->warming = 1;
    }
}

void model_loaders(Model *m, int n)
{
    if (m->moe)
        moe_loaders(m->moe, n);
}

int model_experts(Model *m, ExpertStats *e)
{
    if (!m->moe)
        return 0;
    moe_count(m);
    *e = m->got;
    m->got = (ExpertStats){ .ram = e->ram };
    return 1;
}

int model_experts_ram(Model *m)
{
    if (!m->moe)
        return -1;
    moe_count(m);
    return m->got.ram;
}

int model_warming(Model *m)
{
    if (!m->warming)
        return -1;
    m->warming = moe_warming(m->moe);
    return m->warming;
}

static void use_save(Model *m)
{
    moe_use_save(m->moe);
    m->saved_at = clock_s();
}

void model_answered(Model *m)
{
    if (!m->moe)
        return;
    moe_trim(m->moe);
    if (!m->saved_at || clock_s() - m->saved_at >= 3600)
        use_save(m);
}

void model_end(Model *m)
{
    if (m->moe)
        use_save(m);
}

void ctx_mark(Ctx *c)
{
    if (c->moe)
        moe_ctx_mark(c->moe);
}

void ctx_mark_begin(Ctx *c, int n)
{
    if (!c->m->moe)
        c->begin = n;
    else if (c->moe)
        moe_ctx_mark_begin(c->moe, n);
}

int ctx_begin(const Ctx *c)
{
    if (!c->m->moe)
        return c->begin <= c->len ? c->begin : 0;
    return c->moe ? moe_ctx_begin(c->moe) : 0;
}

void ctx_keep_marks(Ctx *c, int n)
{
    if (c->moe)
        moe_ctx_keep_others(c->moe, n);
}

int ctx_last(const Ctx *c, int n, float *h) { return c->moe && moe_ctx_last(c->moe, n, h); }

// Gemma: the words, keys and values of the first n words; in the sliding layers
// those their rings still hold.
static int copy_words(const Ctx *from, Ctx *to, int n)
{
    if (from == to || n <= 0 || n > to->max || ctx_keeps(from, n) != n)
        return 0;
    int lo = n - RING > oldest(from) ? n - RING : oldest(from);
    for (int l = 0; l < from->m->n_own; l++) {
        const Kv *a = &from->kv[l];
        Kv *b = &to->kv[l];
        kv_room(b, n, to->max);
        for (int p = a->sliding ? lo : 0; p < n; p++) {
            size_t at = a->sliding ? p % RING : p, d = a->d;
            for (int h = 0; h < a->heads; h++) {
                memcpy(b->head[h].k + at * d, a->head[h].k + at * d, d);
                memcpy(b->head[h].v + 2 * at * d, a->head[h].v + 2 * at * d, 2 * d);
                b->head[h].sk[at] = a->head[h].sk[at];
                b->head[h].sv[at] = a->head[h].sv[at];
            }
        }
    }
    memcpy(to->words, from->words, (size_t)n * sizeof *to->words);
    to->len = to->hi = n;
    to->lo = lo;
    to->begin = ctx_begin(from) <= n ? ctx_begin(from) : 0;
    return 1;
}

int ctx_copy(const Ctx *from, Ctx *to, int n)
{
    if (!from->m->moe ? !copy_words(from, to, n) :
        !from->moe || !moe_ctx_copy(from->moe, moe_chat(to), n))
        return 0;
    if (n > to->top)            // the memory of a longer chat before is still there
        to->top = n;
    return 1;
}

int ctx_save_at(const Ctx *c, int n, const char *file)
{
    if (c->m->moe)
        return c->moe ? moe_ctx_save(c->moe, n, file) : -1;
    return ctx_keeps(c, n) == n ? save_words(c, n, file) : -1;
}

// ---- opening ----
static const void *tensor(const Model *m, const char *name, int type, int *rows, int *cols)
{
    for (uint32_t i = 0; i < m->h->n_tensor; i++)
        if (!strcmp(m->tab[i].name, name) && m->tab[i].type == (uint32_t)type) {
            if (rows)
                *rows = m->tab[i].rows;
            if (cols)
                *cols = m->tab[i].cols;
            return m->map + m->tab[i].off;
        }
    fprintf(stderr, "sme: tensor %s is missing in the model file\n", name);
    exit(1);
}

static const SmeTensor *lookup(const Model *m, const char *name)
{
    for (uint32_t i = 0; i < m->h->n_tensor; i++)
        if (!strcmp(m->tab[i].name, name))
            return &m->tab[i];
    fprintf(stderr, "sme: tensor %s is missing in the model file\n", name);
    exit(1);
}

// a matrix of either model: its type says what belongs to it
static Mat q4(const Model *m, const char *fmt, int l)
{
    char name[48], more[56];
    snprintf(name, sizeof name, fmt, l);
    const SmeTensor *t = lookup(m, name);
    Mat w = { .w = m->map + t->off, .rows = t->rows, .cols = t->cols, .type = t->type };
    if (w.type == T_Q4)
        return w;
    snprintf(more, sizeof more, "%s.r", name);
    const float *range = tensor(m, more, T_F32, NULL, NULL);
    w.si = range[0];
    w.so = range[1];
    if (w.type == T_I8) {
        w.f = (const float *)(w.w + (size_t)w.rows * w.cols);
    } else {
        snprintf(more, sizeof more, "%s.f", name);
        w.f = tensor(m, more, T_F32, NULL, NULL);
    }
    return w;
}

static const float *f32(const Model *m, const char *fmt, int l)
{
    char name[48];
    snprintf(name, sizeof name, fmt, l);
    return tensor(m, name, T_F32, NULL, NULL);
}

static Rows rows_of(const Model *m, const char *name)
{
    const SmeTensor *t = lookup(m, name);
    Rows r = { (const int8_t *)(m->map + t->off), NULL, t->rows, t->cols };
    size_t row = t->type == T_N2R ? t->cols / 4 : t->cols;
    r.s = (const float *)(r.w + (size_t)r.rows * row);
    return r;
}

static void layer_open(const Model *m, Layer *y, const char *pre, int l, int sliding, int target, int kv)
{
    char n[48];
#define NAME(part) (snprintf(n, sizeof n, "%s%%d.%s", pre, part), n)
    y->sliding = sliding;
    y->d = sliding ? (int)m->h->d_sliding : (int)m->h->d_full;
    y->attn_norm = f32(m, NAME("attn_norm"), l);
    y->q = q4(m, NAME("attn_q"), l);
    y->q_norm = f32(m, NAME("attn_q_norm"), l);
    if (kv) {
        y->k = q4(m, NAME("attn_k"), l);
        y->k_norm = f32(m, NAME("attn_k_norm"), l);
        y->v = q4(m, NAME("attn_v"), l);
    }
    y->o = q4(m, NAME("attn_output"), l);
    y->post_attn = f32(m, NAME("post_attention_norm"), l);
    y->ffn_norm = f32(m, NAME("ffn_norm"), l);
    y->gate = q4(m, NAME("ffn_gate"), l);
    y->up = q4(m, NAME("ffn_up"), l);
    y->down = q4(m, NAME("ffn_down"), l);
    y->post_ffw = f32(m, NAME("post_ffw_norm"), l);
    if (target) {
        y->ig = q4(m, NAME("inp_gate"), l);
        y->proj = q4(m, NAME("proj"), l);
        y->post_norm = f32(m, NAME("post_norm"), l);
    }
    y->scale = *f32(m, NAME("layer_output_scale"), l);
#undef NAME
}

// The usual size of every place of the keys or values that w makes, from the
// length of its rows. pairs: the rotation mixes place i with i + d/2. The phone
// model keeps 1.
static Even even_of(const Mat *w, int d, int pairs)
{
    Even e = { xmalloc((size_t)w->rows * 4), xmalloc((size_t)w->rows * 4) };
    int nblk = w->cols / 32;
    for (int r = 0; r < w->rows; r++) {
        const uint8_t *base = w->w + (size_t)(r / 4) * nblk * 72;
        const float16 *sw = (const float16 *)(base + (size_t)nblk * 64);
        double sum = w->type == T_Q4 ? 0 : 1;
        for (int b = 0; b < nblk && w->type == T_Q4; b++) {
            double s = k_f16_to_f32(sw[4 * b + r % 4]);
            int whole = 0;
            for (int i = 0; i < 16; i++) {
                int byte = base[64 * b + 16 * (i / 4) + 4 * (r % 4) + i % 4];
                int low = ((byte & 15) ^ 8) - 8, high = ((byte >> 4) ^ 8) - 8;
                whole += low * low + high * high;
            }
            sum += s * s * whole;
        }
        e.more[r] = (float)sum;
    }
    for (int r = 0; r < w->rows; r++) {
        int half = r % d < d / 2 ? r + d / 2 : r - d / 2;
        if (pairs && half > r)
            e.more[r] = e.more[half] = (e.more[r] + e.more[half]) / 2;
    }
    for (int r = 0; r < w->rows; r++) {
        e.more[r] = e.more[r] > 0 ? sqrtf(e.more[r]) : 1.0f;
        e.less[r] = 1.0f / e.more[r];
    }
    return e;
}

static Model *moe_model_open(Model *m, const char *path);

Model *model_open(const char *path)
{
    Model *m = xmalloc(sizeof *m);      // aligned, unlike calloc: busy[] needs it
    memset(m, 0, sizeof *m);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < (off_t)sizeof(SmeHead)) {
        fprintf(stderr, "sme: cannot open %s\n", path);
        return NULL;
    }
    char magic[8];
    if (pread(fd, magic, 8, 0) == 8 && !memcmp(magic, MOE_MAGIC, 8)) {
        close(fd);
        return moe_model_open(m, path);
    }
    m->size = st.st_size;
    m->map = mmap(NULL, m->size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED)
        return NULL;
    m->h = (const SmeHead *)m->map;
    if (memcmp(m->h->magic, SME_MAGIC, 8) || m->h->table_off > m->size ||
        m->h->n_tensor > (m->size - m->h->table_off) / sizeof(SmeTensor)) {
        fprintf(stderr, "sme: %s is not a converted model\n", path);
        return NULL;
    }
    const SmeHead *h = m->h;
    m->tab = (const SmeTensor *)(m->map + h->table_off);

    // the GGUF with the two tables: where it was, or beside the model file
    m->gguf = open(h->gguf, O_RDONLY);
    if (m->gguf < 0) {
        char beside[1024];
        const char *base = strrchr(h->gguf, '/'), *dir = strrchr(path, '/');
        snprintf(beside, sizeof beside, "%.*s%s", dir ? (int)(dir - path + 1) : 0, path,
                 base ? base + 1 : h->gguf);
        m->gguf = open(beside, O_RDONLY);
    }
    if (m->gguf < 0 || fstat(m->gguf, &st) || (uint64_t)st.st_size != h->gguf_size) {
        fprintf(stderr, "sme: the source file %s is missing or has another size\n", h->gguf);
        return NULL;
    }

    m->width = h->width;
    m->vocab = h->n_vocab;
    m->n_layer = h->n_layer;
    m->n_own = h->n_own;
    m->n_ple = h->n_ple;
    m->n_head = h->n_head;
    m->a_layer = h->a_layer;
    m->a_width = h->a_width;
    m->a_head = h->a_head;
    m->n_kv = h->n_kv ? h->n_kv : 1;
    m->phone = lookup(m, "output")->type == T_N2R;
    if (m->phone) {
        const uint64_t *at = tensor(m, "tables", T_RAW, NULL, NULL);
        m->emb_scales = at[0];
        m->ple_scales = at[1];
    }
    if (m->n_layer > MAX_LAYER || m->a_layer > A_LAYER || m->width > K_MAX_WIDTH || m->n_ple > 256 ||
        m->n_kv > KV_HEADS || m->n_head % m->n_kv || m->a_head % m->n_kv) {
        fprintf(stderr, "sme: this model shape is not supported\n");
        return NULL;
    }
    uint64_t mask = h->sliding_mask_lo | (uint64_t)h->sliding_mask_hi << 32;
    for (int l = 0; l < m->n_layer; l++) {
        Layer *y = &m->layer[l];
        layer_open(m, y, "", l, mask >> l & 1, 1, l < m->n_own);
        if (l >= m->n_own)
            continue;
        if (y->k.rows != m->n_kv * y->d || y->v.rows != y->k.rows) {
            fprintf(stderr, "sme: layer %d: the keys have another shape\n", l);
            return NULL;
        }
        y->even_k = even_of(&y->k, y->d, 1);
        y->even_v = even_of(&y->v, y->d, 0);
    }
    for (int l = 0; l < m->n_layer && m->phone; l++) {
        const Layer *y = &m->layer[l];         // one rounding of x serves them
        if (y->gate.si != y->up.si || (l < m->n_own && (y->q.si != y->k.si || y->q.si != y->v.si))) {
            fprintf(stderr, "sme: layer %d: input ranges differ\n", l);
            return NULL;
        }
    }
    for (int l = 0; l < m->a_layer; l++)
        layer_open(m, &m->a[l], "a.", l, h->a_sliding_mask >> l & 1, 0, 0);
    m->a_pre = q4(m, "a.pre", 0);
    m->a_post = q4(m, "a.post", 0);
    m->a_out = q4(m, "a.output", 0);
    m->ple_proj = rows_of(m, "ple_proj");
    m->out = rows_of(m, "output");
    m->ple_norm = f32(m, "ple_norm", 0);
    m->out_norm = f32(m, "output_norm", 0);
    int rows, cols;
    m->sk_basis = f32(m, "sk.basis", 0);
    m->sk_sign = f32(m, "sk.signs", 0);
    m->sk_f = f32(m, "sk.f", 0);
    m->sk_p = q4(m, "sk.p", 0);
    m->sk_bits = tensor(m, "sk.bits", T_RAW, &rows, &cols);
    m->places = m->width / 4;
    if ((m->width != 1536 && m->width != 2560) || m->vocab % K_GROUP || m->sk_p.rows != m->vocab ||
        rows != m->vocab / K_GROUP || cols != m->places * 16) {
        fprintf(stderr, "sme: the sketch does not fit this model\n");
        return NULL;
    }
    m->best = 512;
    m->a_norm = f32(m, "a.output_norm", 0);
    m->rope_full = f32(m, "rope_freqs", 0);
    m->a_rope = f32(m, "a.rope_freqs", 0);
    m->theta_s = powf(h->base_sliding, -2.0f / (float)h->d_sliding);
    m->theta_f = powf(h->base_full, -2.0f / (float)h->d_full);
    if (h->tok_size)
        m->tok = tok_open(m->map + h->tok_off);

    int nff = 0, nq = m->n_head * (int)h->d_full;
    for (int l = 0; l < m->n_layer; l++)
        nff = m->layer[l].gate.rows > nff ? m->layer[l].gate.rows : nff;
    int most = nff > nq ? nff : nq;
    if (most < 2 * m->width)
        most = 2 * m->width;
    size_t B = BATCH, W = m->width;
    m->x = xmalloc(B * W * 4);
    m->t1 = xmalloc(B * W * 4);
    size_t t2 = B * nff, ple_all = (size_t)m->n_layer * m->n_ple;
    m->t2 = xmalloc((t2 > B * ple_all ? t2 : B * ple_all) * 4);
    m->t3 = xmalloc(B * nff * 4);
    m->t4 = xmalloc(B * m->n_ple * 4);
    m->ple = xmalloc(B * ple_all * 4);
    m->qr = xmalloc(B * nq * 4);
    m->kr = xmalloc(B * m->n_kv * h->d_full * 4);
    m->vr = xmalloc(B * m->n_kv * h->d_full * 4);
    m->o = xmalloc(B * nq * 4);
    m->qa = xmalloc(B * most);
    m->qq = xmalloc(2 * B * nq);
    m->qs = xmalloc(B * most / 32 * 4 + 64);
    m->sq = xmalloc(B * m->n_head * 4);
    m->scores = xmalloc(((size_t)m->vocab + 4) * 4);
    m->all = xmalloc((size_t)STATES * m->vocab * 4);
    m->hi = xmalloc(STATES * W);
    m->lo = xmalloc(STATES * W);
    m->sk_tab = xmalloc((size_t)STATES * m->places * 16);
    for (int i = 0; i < CACHE; i++) {
        m->cache[i].id = -1;
        m->cache[i].emb = xmalloc(W * 4);
        m->cache[i].ple = xmalloc(ple_all * 4);
    }
    m->threads = pool_size();
    m->scratch = m->threads;
    m->att_f = calloc(m->threads, sizeof *m->att_f);
    const char *dump = getenv("SME_STATES");
    if (dump)
        m->states = fopen(dump, "wb");
    const char *p = getenv("SME_PREFETCH");
    m->prefetch = p ? atol(p) : 1024;
    m->tile = TILE;
    m->cap_all = m->cap_ram = NO_LIMIT;
    if (m->n_head > ATT_HEADS || m->a_head > ATT_HEADS) {
        fprintf(stderr, "sme: too many heads\n");
        return NULL;
    }
    return m;
}

const Tok *model_tok(const Model *m) { return m->tok; }
int model_vocab(const Model *m) { return m->vocab; }
void model_best(Model *m, int k)
{
    m->best = k < 1 ? 1 : k > m->vocab ? m->vocab : k;
    if (m->moe)
        moe_sketch_best(m->moe, m->best);
}
void model_caps(Model *m, int all, int ram)
{
    if (m->moe) {
        moe_caps(m->moe, all, ram);
        return;
    }
    m->cap_all = all > 0 ? all : NO_LIMIT;
    m->cap_ram = ram > 0 ? ram : NO_LIMIT;
}

void model_tile(Model *m, int kb)
{
    m->tile = (long)kb * 1024;
    if (m->moe)
        moe_tile(kb);
}
void model_prefetch(Model *m, int bytes) { m->prefetch = bytes; }
void model_att_floats(Model *m, int on)
{
    m->att_floats = on;
    if (m->moe)
        moe_floats(on);
}

void model_debug(Model *m, int on)
{
    m->debug = on;
    pool_count(on);
}

void model_phase(Model *m, int writing)
{
    m->phase = writing;
    if (m->moe)
        moe_phase(m->moe, writing);
}

static void moe_model_stats(Model *m, ModelStats *s);
void model_stats(Model *m, ModelStats *s)
{
    if (m->moe) {
        moe_model_stats(m, s);
        return;
    }
    for (int i = 0; i < MODEL_LAYERS; i++) {
        m->st.busy[i] = m->busy[i].s;
        m->busy[i].s = 0;
    }
    *s = m->st;
    memset(&m->st, 0, sizeof m->st);
}

int model_layers(const Model *m) { return m->n_layer; }
long model_tile_kb(const Model *m) { return m->moe ? moe_tile_kb() : m->tile / 1024; }
long model_look_ahead(const Model *m) { return m->moe ? MOE_LOOK_AHEAD : m->prefetch; }

long ctx_bytes(const Ctx *c)
{
    if (c->m->moe)
        return c->moe ? moe_ctx_bytes(c->moe) : 0;
    // the word numbers of a chat that was never used take no memory
    long sum = c->top ? (long)c->max * (long)sizeof *c->words : 0;
    for (int l = 0; l < c->m->n_own; l++)
        sum += (long)c->kv[l].cap * c->kv[l].heads * (3 * c->kv[l].d + 8);
    return sum;
}

void model_parts(Model *m, double *sec)
{
    if (m->moe) {
        moe_times(m->moe, sec, NULL);
        return;
    }
    memcpy(sec, m->sec, sizeof m->sec);
    memset(m->sec, 0, sizeof m->sec);
}

void model_ram_work(Model *m, double *sec, double *bytes)
{
    if (m->moe) {
        moe_ram_work(m->moe, sec, bytes);
        return;
    }
    *sec = m->ram_sec;
    *bytes = m->ram_bytes;
    m->ram_sec = m->ram_bytes = 0;
}
int model_width(const Model *m) { return m->width; }
float model_softcap(const Model *m) { return m->moe ? 0 : m->h->softcap; }

int model_list(Model *m, const char *file)
{
    if (m->moe) {
        if (file)
            fprintf(stderr, "sme: word lists are not for this model; all words are used\n");
        return 0;
    }
    uint8_t *use = NULL;
    int n = m->vocab;
    if (file) {
        FILE *f = fopen(file, "r");
        if (!f)
            return -1;
        use = calloc(m->vocab, 1);
        long id;
        int got = 0;
        for (int c = fgetc(f); c != EOF;) {
            if (c >= '0' && c <= '9') {
                for (id = 0; c >= '0' && c <= '9'; c = fgetc(f))
                    id = id < m->vocab ? id * 10 + c - '0' : id;
                if (id < m->vocab)
                    use[id] = 1, got++;
            } else {
                c = fgetc(f);
            }
        }
        fclose(f);
        if (!got) {
            free(use);
            return -1;
        }
        memset(use, 1, 256);            // <eos>, chat marks and the like
        n = 0;
        for (int i = 0; i < m->vocab; i++)
            n += use[i];
    }
    free(m->listed);
    m->listed = use;
    return n;
}

void model_quiet(Model *m)
{
    if (m->moe) {
        moe_quiet(m->moe);
        m->saved_at = clock_s();
        m->quiet = 1;
        m->warming = 0;
        return;
    }
    madvise((void *)m->map, m->size, MADV_PAGEOUT);
    posix_fadvise(m->gguf, 0, 0, POSIX_FADV_DONTNEED);
}

void model_wake(Model *m)
{
    if (m->moe) {
        moe_wake(m->moe);
        m->quiet = 0;
        m->warming = 1;
        return;
    }
    madvise((void *)m->map, m->size, MADV_WILLNEED);
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < m->size; i += 4096)
        sink ^= m->map[i];
}

static double mat_mb(const Mat *w) { return mat_bytes(w) / 1e6; }

static void moe_model_info(const Model *m);
void model_info(const Model *m)
{
    if (m->moe) {
        moe_model_info(m);
        return;
    }
    double own = 0, shared = 0, helper = 0;
    for (int l = 0; l < m->n_layer; l++) {
        const Layer *y = &m->layer[l];
        double v = mat_mb(&y->q) + mat_mb(&y->o) + mat_mb(&y->gate) + mat_mb(&y->up) +
                   mat_mb(&y->down) + mat_mb(&y->ig) + mat_mb(&y->proj);
        if (l < m->n_own)
            own += v + mat_mb(&y->k) + mat_mb(&y->v);
        else
            shared += v;
    }
    for (int l = 0; l < m->a_layer; l++) {
        const Layer *y = &m->a[l];
        helper += mat_mb(&y->q) + mat_mb(&y->o) + mat_mb(&y->gate) + mat_mb(&y->up) + mat_mb(&y->down);
    }
    helper += mat_mb(&m->a_pre) + mat_mb(&m->a_post);
    double ple = (double)m->ple_proj.rows * m->ple_proj.cols / 1e6;
    double full = (double)m->vocab * (row_bytes(m) + 4) / 1e6;
    double sketch = ((double)m->vocab / K_GROUP * m->places * 16 + mat_mb(&m->sk_p) * 1e6 +
                     4.0 * m->vocab) / 1e6;
    double exact = (double)m->best * (row_bytes(m) + 4) / 1e6;
    double a_out = mat_mb(&m->a_out);
    printf("weights read per word, MB\n");
    printf("  layers 0-%d            %8.1f\n", m->n_own - 1, own);
    printf("  layers %d-%d           %8.1f\n", m->n_own, m->n_layer - 1, shared);
    printf("  per-layer projection  %8.1f\n", ple);
    printf("  output, sketch        %8.1f (+ %.1f for each state: its best %d rows)\n",
           sketch, exact, m->best);
    printf("  output, full list     %8.1f\n", full);
    printf("  helper, one guess     %8.1f (of it its output list %.1f)\n", helper + a_out, a_out);
    printf("reading, per word: %.1f\n", own + ple);
    for (int f = 0; f < 2; f++) {
        double o1 = f ? full : sketch + exact, o3 = f ? full : sketch + 3 * exact;
        double one = own + shared + ple + o1, three = own + shared + 3 * ple + o3 + 2 * (helper + a_out);
        printf("%s: one word per pass %.1f; a pass with 2 guesses %.1f (%.1f per word at 2.0 words per pass)\n",
               f ? "full list" : "sketch   ", one, three, three / 2);
    }
    // a row of the word table and one of the per-layer table, as table_row reads them
    int w = m->width, p = m->n_layer * m->n_ple;
    double tables = m->phone ? w / 4 + 4 + p / 2 + p / 256 * 4 : (w + p) / 256 * 210;
    printf("plus per word %.1f KB from the two tables in the source file\n", tables / 1e3);
    printf("file %.0f MB\n", (double)m->size / 1e6);
}
