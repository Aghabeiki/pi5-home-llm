// The model with experts: linear attention (KDA) in most layers, attention over
// all words (MLA) in a few, and 8 of 128 experts per word and layer. A batch
// goes through layer by layer, so an expert that is missing is fetched once.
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
#include "moe.h"
#include "moe_list.h"
#include "moe_store.h"
#include "pool.h"

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

#define DIM 1536                // width of the model
#define HEADS 16
#define KDA 128                 // size of one head of the linear attention
#define INNER (HEADS * KDA)     // 2048
#define PIECE 64                // words of one pass through a layer's attention
#define EXPERT_FF 512
#define MAX_USED 16
#define TILE (64L << 10)        // most bytes of one piece of a matrix (best on the Pi)
#define CHUNK 32                // and most row groups of one
#define EXPERT_WORDS 64         // most words of one expert taken together
#define ROUTE_WORDS 32          // words and experts of one piece of the router
#define ROUTE_PART 16
#define SPAN 192                // earlier words of one piece of the attention
#define ASK 8                   // most words that walk through them together
#define SPANS 16                // pieces in one round, when threads share a word
#define EXACT_FROM 0.2f         // a largest weight from here: values in floats
static float exact_from = EXACT_FROM;   // moe_floats
#define QK_NOPE 128             // query values of one head before its matrix
#define V_HEAD 128
#define KV 512                  // shared keys and values
#define ROPE 64
#define KEY (KV + ROPE)         // bytes of one remembered word
#define MARKS 3             // 0: where system text and tools end; 1, 2: the newest others
#define ROUND 32            // most experts of one round while a stop may come
#define LONG_BATCH 64       // more words than this: a stop is looked for
#define RAM_WORDS 4         // up to this many words the experts wait for the RAM
#define CACHE 1024              // input vectors kept
#define EMB_ROW ((DIM / 32) * 18)
#define STATE_PART ((size_t)HEADS * KDA * KDA)
#define HIST_PART ((size_t)3 * 3 * INNER)   // q, k, v: the last 3 inputs

#define die(...) (fprintf(stderr, "sme: " __VA_ARGS__), fputc('\n', stderr), exit(1))

typedef struct {
    int type, rows, cols, nblk;
    const uint8_t *w;
    const float16 *off;         // Q4_1 only
} Mat;

typedef struct {
    int mla, sparse;
    const float *attn_norm, *ffn_norm;
    // linear attention
    const float *conv[3], *dt, *a, *o_norm;
    const float *beta;
    Mat q, k, v, fa, ga, out;
    // attention over all words
    Mat q_a, q_b, kv_a, k_b, v_b, gate;
    const float *q_a_norm, *kv_norm;
    // feed forward: dense (layer 0) or shared part + experts
    Mat ff_gate, ff_up, ff_down;
    const float *router, *bias;
    const float16 *exp_off[3];
} Layer;

struct Moe {
    const MoeHead *h;
    const SmeTensor *tab;
    const uint8_t *map;
    size_t size;
    int gguf;                   // input word list
    Layer layer[MOE_LAYERS];
    const float *out_norm;
    Mat output;
    MoeList *list;              // short output list, NULL: an older file
    Store *store;
    double clock;               // words processed: the time of the scores
    char *use_path;
    struct { int id; float v[DIM]; } *cache;
    // one batch
    int cap, last;              // words the buffers hold, words of the last pass
    float *x, *normed;
    int8_t *qa;                 // normed, rounded for the matrices
    float *qs;
    int64_t *acc;
    int16_t *chosen;            // [layer][word][MAX_USED]
    float *weight;              // [word][MAX_USED]
    int *idx;
    atomic_flag *busy;
    struct Work *work;          // per thread
    moe_probe_fn probe;
    void *probe_arg;
    float *probed;
    // stop, threads, times
    moe_stop_fn stop;
    void *stop_arg;
    int watched, stopped;       // this batch is long enough to stop; it was told to
    int cap_all, cap_ram, phase;
    double ram_s, ram_bytes, part_s[PARTS], layer_s[2][MOE_LAYERS];
    // to open the expert store again
    char *gguf_path;
    uint64_t *exp_at;
    uint8_t *exp_type;
    int loaders;
    long room;                  // -1: all experts
    MoeStats carry;             // counts of a store that was closed
    uint64_t id;                // of the prepared file
};

typedef struct {
    int8_t *k;                  // [cap][KEY]
    float *s;                   // [cap][2]
} Mem;

typedef struct { int len, has_h; long made; float *state, *hist, h[DIM]; } Mark;

struct MoeCtx {
    Moe *m;
    int len, max, mem_cap, n_kda, n_mla;
    int *words;
    float *state, *hist;        // of the linear attention layers, one after another
    Mem mem[MOE_LAYERS];
    Mark mark[MARKS];
    long made;
    int others, has_h;          // most marks besides the beginning; last_h is of the last word
    float last_h[DIM];
};

static void *xalloc(size_t n)
{
    void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
    if (!p)
        die("out of memory (%zu bytes)", n);
    return p;
}

static void *xzero(size_t n) { return memset(xalloc(n), 0, n); }

// ---- threads ----
typedef void (*item_fn)(void *arg, int item, int worker);
typedef struct { item_fn fn; void *arg; int n; atomic_int next; } Job;

static void job_run(void *arg, int id, int n)
{
    (void)n;
    Job *j = arg;
    int i;
    while ((i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->n)
        j->fn(j->arg, i, id);
}

static int par_cap = POOL_MAX;          // most threads of a job: moe_caps

// pieces from a shared counter: a busy core does not hold up the others
static void par_max(int n, item_fn fn, void *arg, int cap)
{
    Job j = { fn, arg, n, 0 };
    if (n <= 1 || pool_size() == 1 || cap == 1) {
        for (int i = 0; i < n; i++)
            fn(arg, i, 0);
        return;
    }
    pool_run_any(job_run, &j, cap);
}

static void par(int n, item_fn fn, void *arg) { par_max(n, fn, arg, par_cap); }

static double clock_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// asked between layers, pieces and rounds of experts of a long batch
static int stopped(Moe *m)
{
    if (!m->stopped && m->watched && m->stop(m->stop_arg))
        m->stopped = 1;
    return m->stopped;
}

// ---- rounded inputs and matrices ----
// Inputs are kept in groups of 4 words: a[nblk][nin][32], sa[nblk][nin].
typedef struct { int n, nblk; int8_t *a; float *sa; } Quant;

static int8_t *q_at(const Quant *q, int group) { return q->a + (size_t)group * 4 * 32 * q->nblk; }
static float *s_at(const Quant *q, int group) { return q->sa + (size_t)group * 4 * q->nblk; }

typedef struct { const float *x; Quant *q; } Round;

static void round_item(void *arg, int group, int worker)
{
    (void)worker;
    Round *r = arg;
    Quant *q = r->q;
    int nin = q->n - 4 * group < 4 ? q->n - 4 * group : 4;
    k_quant_rows(r->x + (size_t)group * 4 * q->nblk * 32, nin, q->nblk * 32,
                 q_at(q, group), s_at(q, group));
}

// rounds n vectors of cols values into q (which has room)
static void quantize(const float *x, int n, int cols, Quant *q)
{
    q->n = n;
    q->nblk = cols / 32;
    Round r = { x, q };
    par((n + 3) / 4, round_item, &r);
}

// 4 rows of a matrix times 1..4 inputs: out[j][row]
static void mat_group(const Mat *m, long g4, const int8_t *a, const float *sa,
                      const float *sum, int nin, float *out)
{
    size_t weights = (size_t)m->nblk * (m->type == T_Q8 ? 128 : 64);
    const uint8_t *w = m->w + g4 * (weights + (size_t)m->nblk * 8);
    const float16 *sw = (const float16 *)(w + weights);
    if (m->type == T_Q8) {
        k_q8_gemm(m->nblk, w, sw, a, sa, nin, out, MOE_LOOK_AHEAD);
    } else {
        k_q4_gemm(m->nblk, w, sw, a, sa, nin, out, MOE_LOOK_AHEAD);
        if (m->off)
            k_offsets_add(m->nblk, m->off + g4 * m->nblk * 4, sum, nin, out);
    }
}

static long tile_bytes = TILE;          // moe_tile

// Row groups of one piece of a matrix: it stays in the cache while all words
// use it, so it comes from RAM once and not once for every 4 words.
static int piece_groups(const Mat *m, int most)
{
    long group = (long)m->nblk * (m->type == T_Q8 ? 136 : 72), per = tile_bytes / group;
    per = per > most ? most : per;
    return per < 1 ? 1 : (int)per;
}

// rows 4 * first .. 4 * last of the matrix times every input of q: the values of
// input j begin at y + j * step
static void mat_part(const Mat *m, int first, int last, const Quant *q, float *y, size_t step)
{
    float sum[4 * 144], out[16];
    for (int w = 0; 4 * w < q->n; w++) {
        int nin = q->n - 4 * w < 4 ? q->n - 4 * w : 4;
        const int8_t *a = q_at(q, w);
        const float *sa = s_at(q, w);
        if (m->off)
            k_block_sums(a, sa, m->nblk, nin, sum);
        for (int g = first; g < last; g++) {
            mat_group(m, g, a, sa, sum, nin, out);
            for (int j = 0; j < nin; j++)
                memcpy(y + (size_t)(4 * w + j) * step + 4 * (g - first), out + 4 * j, 16);
        }
    }
}

typedef struct { const Mat *m; const Quant *q; float *y; int per; } Run;

static void run_item(void *arg, int item, int worker)
{
    (void)worker;
    Run *r = arg;
    int groups = r->m->rows / 4, first = item * r->per;
    int last = first + r->per < groups ? first + r->per : groups;
    mat_part(r->m, first, last, r->q, r->y + 4 * (size_t)first, r->m->rows);
}

// y[word][rows] = matrix * every input of q
static void mat_run(const Mat *m, const Quant *q, float *y)
{
    if (q->nblk != m->nblk)
        die("a matrix and its input do not fit");
    int groups = m->rows / 4, most = groups / 16;       // enough pieces for the threads
    most = most < 1 ? 1 : most > CHUNK ? CHUNK : most;
    Run r = { m, q, y, piece_groups(m, most) };
    par((groups + r.per - 1) / r.per, run_item, &r);
}

// ---- small steps ----
static void norm(float *y, const float *x, const float *w, float eps, int n)
{
    float rms = k_rms(x, n);
    k_scale_mul(y, x, w, 1.0f / sqrtf(rms * rms + eps), n);
}

typedef struct { float *y; const float *x, *w; float eps; const int *idx; } Norms;

static void norm_item(void *arg, int t, int worker)
{
    (void)worker;
    Norms *n = arg;
    norm(n->y + (size_t)t * DIM, n->x + (size_t)(n->idx ? n->idx[t] : t) * DIM, n->w, n->eps, DIM);
}

static void norms(float *y, const float *x, const int *idx, int n, const float *w, float eps)
{
    Norms a = { y, x, w, eps, idx };
    par(n, norm_item, &a);
}

// ---- scratch of one thread ----
// one expert for up to EXPERT_WORDS words
typedef struct {
    int8_t a[EXPERT_WORDS * DIM], ha[EXPERT_WORDS * EXPERT_FF];
    float sa[EXPERT_WORDS * DIM / 32], hs[EXPERT_WORDS * EXPERT_FF / 32];
    float gate[EXPERT_WORDS * EXPERT_FF], up[EXPERT_WORDS * EXPERT_FF];
    float y[EXPERT_WORDS * DIM];
} ExpertWork;

// attention over all words: the running sums of up to ASK words, and one piece
typedef struct {
    float sum[ASK][HEADS * KV], part[HEADS * KV];
} AttWork;

struct Work {
    // one head of the linear attention
    float keep[KDA], k[KDA], q[KDA], v[KDA], o[KDA];
    ExpertWork *expert;         // made when first used
    AttWork *att;
};

// ---- linear attention ----
typedef struct {
    const Layer *l;
    int n;
    const float *proj;          // q, k, v, f_a, g_a: 5 x [n][INNER]
    const float *beta;          // [n][HEADS]
    float *state, *hist, *out;  // out: [n][INNER]
    struct Work *work;
    float eps, bound;
} Kda;

// The last 3 words of a head's channels and the present one, weighted (the
// convolution), then silu.
static void conv_step(const float *w, const float *hist, const float *x, int head,
                      int t, float *y)
{
    const int c = head * KDA;
    const float *in[3];
    for (int s = 0; s < 3; s++) {
        int back = t + s - 3;                   // word of this piece, or before it
        in[s] = (back < 0 ? hist + (size_t)(3 + back) * INNER : x + (size_t)back * INNER) + c;
    }
    k_conv_silu(y, in[0], in[1], in[2], x + (size_t)t * INNER + c, w + 4 * c, KDA);
}

static void kda_item(void *arg, int head, int worker)
{
    Kda *k = arg;
    const Layer *l = k->l;
    struct Work *s = &k->work[worker];
    int n = k->n;
    const float *proj[5];
    for (int i = 0; i < 5; i++)
        proj[i] = k->proj + (size_t)i * PIECE * INNER;
    float *state = k->state + (size_t)head * KDA * KDA;
    float steep = l->a[head];
    for (int t = 0; t < n; t++) {
        float *v[3] = { s->q, s->k, s->v };
        for (int i = 0; i < 3; i++)
            conv_step(l->conv[i], k->hist + (size_t)i * 3 * INNER, proj[i], head, t, v[i]);
        k_l2_norm(s->q, s->q, k->eps, KDA);
        k_l2_norm(s->k, s->k, k->eps, KDA);
        const float *fa = proj[3] + (size_t)t * INNER + head * KDA;
        for (int i = 0; i < KDA; i++)
            s->keep[i] = (fa[i] + l->dt[head * KDA + i]) * steep;
        k_sigmoid(s->keep, s->keep, KDA);
        k_exp_mul(s->keep, s->keep, k->bound, KDA);
        k_kda_step(state, s->keep, s->k, s->v, s->q, k->beta[t * HEADS + head],
                   1.0f / sqrtf((float)KDA), s->o);
        float *y = k->out + (size_t)t * INNER + head * KDA;
        norm(y, s->o, l->o_norm, k->eps, KDA);
        const float *ga = proj[4] + (size_t)t * INNER + head * KDA;
        k_sigmoid(s->q, ga, KDA);
        for (int i = 0; i < KDA; i++)
            y[i] *= s->q[i];
    }
    // keep this head's last 3 inputs for the next piece
    for (int i = 0; i < 3; i++) {
        float next[3][KDA];
        float *h = k->hist + (size_t)i * 3 * INNER + head * KDA;
        for (int t = 0; t < 3; t++) {
            int from = n + t - 3;
            const float *src = from < 0 ? h + (size_t)(3 + from) * INNER
                                        : proj[i] + (size_t)from * INNER + head * KDA;
            memcpy(next[t], src, sizeof next[t]);
        }
        for (int t = 0; t < 3; t++)
            memcpy(h + (size_t)t * INNER, next[t], sizeof next[t]);
    }
}

// buffers for one piece of attention, made once
typedef struct {
    float *normed, *proj, *big, *out;
    float beta[PIECE * HEADS];
    Quant qx, qy;
} Piece;

static Piece *piece(void)
{
    static Piece p;
    if (!p.normed) {
        p.normed = xalloc((size_t)PIECE * DIM * 4);
        p.proj = xalloc((size_t)5 * PIECE * INNER * 4);
        p.big = xalloc((size_t)PIECE * 3072 * 4);
        p.out = xalloc((size_t)PIECE * DIM * 4);
        p.qx.a = xalloc((size_t)PIECE * 3072);
        p.qx.sa = xalloc((size_t)PIECE * 3072 / 8);
        p.qy.a = xalloc((size_t)PIECE * 4608);
        p.qy.sa = xalloc((size_t)PIECE * 4608 / 8);
    }
    return &p;
}

typedef struct { float *x; const float *add; } Adds;

static void add_item(void *arg, int t, int worker)
{
    (void)worker;
    Adds *a = arg;
    k_add(a->x + (size_t)t * DIM, a->add + (size_t)t * DIM, DIM);
}

static void kda_layer(MoeCtx *c, int li, int nth, int nw)
{
    Moe *m = c->m;
    const Layer *l = &m->layer[li];
    Piece *p = piece();
    float eps = m->h->eps;
    for (int at = 0; at < nw && !stopped(m); at += PIECE) {
        int n = nw - at < PIECE ? nw - at : PIECE;
        float *x = m->x + (size_t)at * DIM;
        norms(p->normed, x, NULL, n, l->attn_norm, eps);
        quantize(p->normed, n, DIM, &p->qx);
        const Mat *mat[5] = { &l->q, &l->k, &l->v, &l->fa, &l->ga };
        for (int i = 0; i < 5; i++)
            mat_run(mat[i], &p->qx, p->proj + (size_t)i * PIECE * INNER);
        for (int t = 0; t < n; t++) {
            k_f32_rows(HEADS, DIM, l->beta, p->normed + (size_t)t * DIM, p->beta + t * HEADS);
            k_sigmoid(p->beta + t * HEADS, p->beta + t * HEADS, HEADS);
        }
        Kda k = { l, n, p->proj, p->beta, c->state + (size_t)nth * STATE_PART,
                  c->hist + (size_t)nth * HIST_PART, p->big, m->work, eps, m->h->gate_bound };
        par(HEADS, kda_item, &k);
        quantize(p->big, n, INNER, &p->qy);
        mat_run(&l->out, &p->qy, p->out);
        if (m->probed)
            memcpy(m->probed + (size_t)at * DIM, p->out, (size_t)n * DIM * 4);
        Adds a = { x, p->out };
        par(n, add_item, &a);
    }
}

// ---- attention over all words ----
static void mem_room(MoeCtx *c, int need)
{
    if (need <= c->mem_cap)
        return;
    int cap = (need + 255) & ~255;
    for (int l = 0; l < c->n_mla; l++) {
        c->mem[l].k = realloc(c->mem[l].k, (size_t)cap * KEY);
        c->mem[l].s = realloc(c->mem[l].s, (size_t)cap * 8);
        if (!c->mem[l].k || !c->mem[l].s)
            die("no memory for the chat");
    }
    c->mem_cap = cap;
}

static void rope_of(const Moe *m, int pos, float *cos_, float *sin_)
{
    for (int i = 0; i < ROPE / 2; i++) {
        float angle = (float)pos * powf(m->h->rope_base, -2.0f * i / ROPE);
        cos_[i] = cosf(angle);
        sin_[i] = sinf(angle);
    }
}

// The queries of the words of one piece, ready to be compared with the keys,
// and the values they get back, rounded for the matrix behind them.
typedef struct {
    int8_t q[PIECE][HEADS][KV], qpe[PIECE][HEADS][ROPE];
    float sq[PIECE][HEADS][2];          // their scales
    int8_t va[PIECE][HEADS][KV];
    float vs[PIECE][HEADS][KV / 32];
} Queries;

typedef struct {
    const Moe *m;
    const Layer *l;
    const Mem *mem;
    int pos0;                   // position of the piece's first word
    const int *idx;             // words of the piece that need an output
    int want;                   // how many
    int groups;                 // of words that walk through the earlier words
    const float *q_b;           // [n][3072]
    const float *gate;          // [n][HEADS]
    float *out;                 // [want][HEADS * V_HEAD]
    Queries *s;
    struct Work *work;
} Mla;

// One head of all words: its part of k_b for 4 words at a time, so that the
// part comes from RAM once.
static void query_item(void *arg, int head, int worker)
{
    (void)worker;
    Mla *a = arg;
    long base = (long)head * (KV / 4);      // this head's part of k_b
    for (int i = 0; i < a->want; i += 4) {
        int nin = a->want - i < 4 ? a->want - i : 4;
        float in[4][QK_NOPE], wide[4][KV], sa[4 * QK_NOPE / 32], four[16];
        int8_t qa[4 * QK_NOPE];
        const float *qb[4];
        for (int j = 0; j < nin; j++) {
            qb[j] = a->q_b + (size_t)a->idx[i + j] * HEADS * (QK_NOPE + ROPE) +
                    head * (QK_NOPE + ROPE);
            memcpy(in[j], qb[j], sizeof in[j]);
        }
        k_quant_rows(in[0], nin, QK_NOPE, qa, sa);
        for (int g = 0; g < KV / 4; g++) {
            mat_group(&a->l->k_b, base + g, qa, sa, NULL, nin, four);
            for (int j = 0; j < nin; j++)
                memcpy(wide[j] + 4 * g, four + 4 * j, 16);
        }
        for (int j = 0; j < nin; j++) {
            float cos_[ROPE / 2], sin_[ROPE / 2], pe[ROPE];
            rope_of(a->m, a->pos0 + a->idx[i + j], cos_, sin_);
            memcpy(pe, qb[j] + QK_NOPE, sizeof pe);
            k_rope_pairs(pe, cos_, sin_, ROPE);
            a->s->sq[i + j][head][0] = k_quant_vec(wide[j], KV, a->s->q[i + j][head]);
            a->s->sq[i + j][head][1] = k_quant_vec(pe, ROPE, a->s->qpe[i + j][head]);
        }
    }
}

static float largest(const float *x, int n)
{
    float top[8], best = -INFINITY;
    int i = 0;
    for (int l = 0; l < 8; l++)
        top[l] = -INFINITY;
    for (; i + 8 <= n; i += 8)
        for (int l = 0; l < 8; l++)
            top[l] = x[i + l] > top[l] ? x[i + l] : top[l];
    for (; i < n; i++)
        best = x[i] > best ? x[i] : best;
    for (int l = 0; l < 8; l++)
        best = top[l] > best ? top[l] : best;
    return best;
}

// log(exp(a) + exp(b))
static float log_add(float a, float b)
{
    float hi = a > b ? a : b, lo = a > b ? b : a;
    return hi + log1pf(expf(lo - hi));
}

// One word against the earlier words [from, from + n). log_sum[h] gets the log
// of the sum of exp(score), y[h] the values weighted with the softmax of this
// piece alone. first: log_sum of the piece at position 0, NULL for that one.
// It decides about the whole numbers: the share of the largest weight is at
// most its share beside these two pieces, and the rule may not depend on what
// else was done before.
static void att_piece(const Mla *a, int word, int from, int n, const float *first,
                      float *log_sum, float *y)
{
    const Mem *mem = a->mem;
    const Queries *q = a->s;
    const int8_t *k = mem->k + (size_t)from * KEY;
    int32_t d1[HEADS * SPAN], d2[HEADS * SPAN];
    float p[HEADS][SPAN], s0[SPAN], s1[SPAN], share[HEADS];
    k_attn_scores(q->q[word][0], HEADS, k, KEY, n, KV, d1);
    k_attn_scores(q->qpe[word][0], HEADS, k + KV, KEY, n, ROPE, d2);
    for (int j = 0; j < n; j++) {
        s0[j] = mem->s[2 * (from + j)];
        s1[j] = mem->s[2 * (from + j) + 1];
    }
    float scale = 1.0f / sqrtf((float)a->m->h->qk_dim);
    for (int h = 0; h < HEADS; h++) {
        float x = q->sq[word][h][0] * scale, z = q->sq[word][h][1] * scale;
        for (int j = 0; j < n; j++)
            p[h][j] = x * s0[j] * (float)d1[h * n + j] + z * s1[j] * (float)d2[h * n + j];
        float top = largest(p[h], n);
        k_softmax(p[h], n);
        share[h] = k_top_of(p[h], n);
        log_sum[h] = top - logf(share[h]);
        if (first)
            share[h] = expf(top - log_add(first[h], log_sum[h]));
    }
    memset(y, 0, (size_t)HEADS * KV * 4);
    int four = (n + 3) & ~3;            // the whole-number kernel takes fours
    for (int h0 = 0; h0 < HEADS; h0 += 4) {
        float most = 0;
        for (int h = h0; h < h0 + 4; h++)
            most = share[h] > most ? share[h] : most;
        if (most >= exact_from) {
            float w[4 * SPAN];
            for (int j = 0; j < n; j++)
                for (int h = 0; h < 4; h++)
                    w[4 * j + h] = p[h0 + h][j] * s0[j];
            k_add_heads(y + (size_t)h0 * KV, KV, 4, k, KEY, w, n, KV);
        } else {
            int8_t w[4 * SPAN];
            float g[SPAN], by[4];
            memset(g, 0, sizeof g);
            for (int h = 0; h < 4; h++) {
                for (int j = 0; j < n; j++)
                    g[j] = p[h0 + h][j] * s0[j];
                by[h] = k_mix_round(g, 1.0f, four, w + 4 * h);
            }
            k_mix_heads(y + (size_t)h0 * KV, KV, 4, k, KEY, w, by, four, KV);
        }
    }
}

// adds a piece to the sums so far, which stay normalised; in the order of the
// pieces, whoever computed them
static void att_fold(float *log_sum, float *sum, const float *new_log, const float *part)
{
    for (int h = 0; h < HEADS; h++) {
        float all = log_add(log_sum[h], new_log[h]);
        float x = expf(log_sum[h] - all), z = expf(new_log[h] - all);
        float *s = sum + h * KV;
        const float *p = part + h * KV;
        for (int i = 0; i < KV; i++)
            s[i] = s[i] * x + p[i] * z;
        log_sum[h] = all;
    }
}

// the finished sums of a word, rounded for v_b
static void att_end(const Mla *a, int word, const float *sum)
{
    for (int h = 0; h < HEADS; h++)
        k_quant_rows(sum + h * KV, 1, KV, a->s->va[word][h], a->s->vs[word][h]);
}

// earlier words of this word, itself included
static int keys_of(const Mla *a, int word) { return a->pos0 + a->idx[word] + 1; }

static AttWork *att_work(struct Work *s)
{
    if (!s->att)
        s->att = xalloc(sizeof *s->att);
    return s->att;
}

// Up to ASK words of one thread walk through the earlier words together.
static void att_group(void *arg, int item, int worker)
{
    Mla *a = arg;
    AttWork *s = att_work(&a->work[worker]);
    int w0 = item * a->want / a->groups, nw = (item + 1) * a->want / a->groups - w0;
    float log_sum[ASK][HEADS], first[ASK][HEADS], part_log[HEADS];
    int longest = keys_of(a, w0 + nw - 1);
    for (int from = 0; from < longest; from += SPAN)
        for (int i = 0; i < nw; i++) {
            int n = keys_of(a, w0 + i) - from;
            if (n <= 0)
                continue;
            n = n < SPAN ? n : SPAN;
            if (!from) {
                att_piece(a, w0 + i, 0, n, NULL, log_sum[i], s->sum[i]);
                memcpy(first[i], log_sum[i], sizeof first[i]);
            } else {
                att_piece(a, w0 + i, from, n, first[i], part_log, s->part);
                att_fold(log_sum[i], s->sum[i], part_log, s->part);
            }
        }
    for (int i = 0; i < nw; i++)
        att_end(a, w0 + i, s->sum[i]);
}

// Few words: the threads share the earlier words, a round of pieces at a time.
typedef struct {
    Mla *a;
    int w0, nw, from;                   // words of the group, first piece of the round
    int done;                           // words of the group that ended before it
    float (*part)[HEADS * KV];          // [SPANS][ASK] as far as used
    float part_log[SPANS][ASK][HEADS], log_sum[ASK][HEADS], first[ASK][HEADS];
    float sum[ASK][HEADS * KV];
} Shared;

static void span_item(void *arg, int item, int worker)
{
    (void)worker;
    Shared *s = arg;
    int from = s->from + item * SPAN;
    for (int i = 0; i < s->nw; i++) {
        int n = keys_of(s->a, s->w0 + i) - from;
        if (n > 0)
            att_piece(s->a, s->w0 + i, from, n < SPAN ? n : SPAN, s->first[i],
                      s->part_log[item][i], s->part[item * s->nw + i]);
    }
}

static void fold_item(void *arg, int item, int worker)
{
    (void)worker;
    Shared *s = arg;
    int i = s->done + item;
    for (int r = 0; r < SPANS; r++)
        if (keys_of(s->a, s->w0 + i) > s->from + r * SPAN)
            att_fold(s->log_sum[i], s->sum[i], s->part_log[r][i], s->part[r * s->nw + i]);
    if (keys_of(s->a, s->w0 + i) <= s->from + SPANS * SPAN)
        att_end(s->a, s->w0 + i, s->sum[i]);
}

static void att_shared(Mla *a, int w0, int nw)
{
    static Shared s;
    static float (*part)[HEADS * KV];
    if (!part)
        part = xalloc((size_t)SPANS * ASK * sizeof *part);
    s.a = a, s.w0 = w0, s.nw = nw, s.part = part;
    for (int i = 0; i < nw; i++) {                  // the piece at position 0 first
        int n = keys_of(a, w0 + i);
        att_piece(a, w0 + i, 0, n < SPAN ? n : SPAN, NULL, s.log_sum[i], s.sum[i]);
        memcpy(s.first[i], s.log_sum[i], sizeof s.first[i]);
        if (n <= SPAN)
            att_end(a, w0 + i, s.sum[i]);
    }
    int longest = keys_of(a, w0 + nw - 1);
    for (s.from = SPAN; s.from < longest; s.from += SPANS * SPAN) {
        int left = (longest - s.from + SPAN - 1) / SPAN;
        par(left < SPANS ? left : SPANS, span_item, &s);
        // words that ended in an earlier round are finished
        for (s.done = 0; keys_of(a, w0 + s.done) <= s.from; s.done++)
            ;
        par(nw - s.done, fold_item, &s);
    }
}

static void attend(Mla *a)
{
    int threads = pool_size() < par_cap ? pool_size() : par_cap;
    if (a->want >= 4 * threads) {       // as many groups for every thread
        int each = (a->want + ASK * threads - 1) / (ASK * threads);
        a->groups = each * threads;
        par(a->groups, att_group, a);
        return;
    }
    for (int w0 = 0; w0 < a->want; w0 += ASK)
        att_shared(a, w0, a->want - w0 < ASK ? a->want - w0 : ASK);
}

// One head of all words: its part of v_b, then the gate.
static void value_item(void *arg, int head, int worker)
{
    (void)worker;
    Mla *a = arg;
    long base = (long)head * (V_HEAD / 4);
    for (int i = 0; i < a->want; i += 4) {
        int nin = a->want - i < 4 ? a->want - i : 4;
        int8_t va[4 * KV];
        float vs[4 * KV / 32], y[4][V_HEAD], four[16];
        for (int b = 0; b < KV / 32; b++)
            for (int j = 0; j < nin; j++) {
                memcpy(va + 32 * (b * nin + j), a->s->va[i + j][head] + 32 * b, 32);
                vs[b * nin + j] = a->s->vs[i + j][head][b];
            }
        for (int g = 0; g < V_HEAD / 4; g++) {
            mat_group(&a->l->v_b, base + g, va, vs, NULL, nin, four);
            for (int j = 0; j < nin; j++)
                memcpy(y[j] + 4 * g, four + 4 * j, 16);
        }
        for (int j = 0; j < nin; j++) {
            float gate;
            k_sigmoid(&gate, a->gate + (size_t)a->idx[i + j] * HEADS + head, 1);
            float *out = a->out + (size_t)(i + j) * HEADS * V_HEAD + head * V_HEAD;
            for (int v = 0; v < V_HEAD; v++)
                out[v] = y[j][v] * gate;
        }
    }
}

// need: one byte per word of the batch, NULL = every word wants an output
static void mla_layer(MoeCtx *c, int li, int nth, int nw, const uint8_t *need)
{
    Moe *m = c->m;
    const Layer *l = &m->layer[li];
    Mem *mem = &c->mem[nth];
    Piece *p = piece();
    float eps = m->h->eps;
    static Queries *queries;
    if (!queries)
        queries = xalloc(sizeof *queries);
    for (int at = 0; at < nw && !stopped(m); at += PIECE) {
        int n = nw - at < PIECE ? nw - at : PIECE;
        float *x = m->x + (size_t)at * DIM;
        norms(p->normed, x, NULL, n, l->attn_norm, eps);
        quantize(p->normed, n, DIM, &p->qx);

        // the keys and values of these words
        float *kv = p->proj;                        // [n][576]
        mat_run(&l->kv_a, &p->qx, kv);
        for (int t = 0; t < n; t++) {
            float *y = kv + (size_t)t * KEY, cos_[ROPE / 2], sin_[ROPE / 2];
            int pos = c->len + at + t;
            norm(y, y, l->kv_norm, eps, KV);
            rope_of(m, pos, cos_, sin_);
            k_rope_pairs(y + KV, cos_, sin_, ROPE);
            mem->s[2 * pos] = k_quant_vec(y, KV, mem->k + (size_t)pos * KEY);
            mem->s[2 * pos + 1] = k_quant_vec(y + KV, ROPE, mem->k + (size_t)pos * KEY + KV);
        }

        int idx[PIECE], want = 0;
        for (int t = 0; t < n; t++)
            if (!need || need[at + t])
                idx[want++] = t;
        if (!want)
            continue;
        float *q_a = p->proj + PIECE * KEY;         // [n][256]
        float *gate = q_a + PIECE * 256;            // [n][HEADS]
        mat_run(&l->q_a, &p->qx, q_a);
        for (int t = 0; t < n; t++)
            norm(q_a + t * 256, q_a + t * 256, l->q_a_norm, eps, 256);
        mat_run(&l->gate, &p->qx, gate);
        quantize(q_a, n, 256, &p->qy);
        mat_run(&l->q_b, &p->qy, p->big);           // [n][3072]
        // p->out holds HEADS * V_HEAD = 2048 per word: one more buffer
        float *heads = p->proj + PIECE * (KEY + 256 + HEADS);
        Mla a = { m, l, mem, c->len + at, idx, want, 0, p->big, gate, heads, queries, m->work };
        par(HEADS, query_item, &a);
        attend(&a);
        par(HEADS, value_item, &a);
        quantize(heads, want, HEADS * V_HEAD, &p->qy);
        mat_run(&l->out, &p->qy, p->out);
        for (int i = 0; i < want; i++) {
            k_add(x + (size_t)idx[i] * DIM, p->out + (size_t)i * DIM, DIM);
            if (m->probed)
                memcpy(m->probed + (size_t)(at + idx[i]) * DIM, p->out + (size_t)i * DIM, DIM * 4);
        }
    }
}

// ---- feed forward ----
typedef struct { Moe *m; const Layer *l; const int *idx; int li, n; float *p; } Router;

// The router's scores: 16 experts' rows for some words, so that the rows come
// from RAM once for all of them.
static void score_item(void *arg, int item, int worker)
{
    (void)worker;
    Router *r = arg;
    int ne = r->m->h->n_expert, parts = (ne + ROUTE_PART - 1) / ROUTE_PART;
    int first = item / parts * ROUTE_WORDS, e = item % parts * ROUTE_PART;
    int last = first + ROUTE_WORDS < r->n ? first + ROUTE_WORDS : r->n;
    for (int j = first; j < last; j++)
        k_f32_rows(ne - e < ROUTE_PART ? ne - e : ROUTE_PART, DIM,
                   r->l->router + (size_t)e * DIM, r->m->normed + (size_t)j * DIM,
                   r->p + (size_t)j * ne + e);
}

// the 8 experts of a word and their weights: first the 4 best of 8 groups (by
// their two best), then the 8 best in those
static void route_item(void *arg, int j, int worker)
{
    (void)worker;
    Router *r = arg;
    Moe *m = r->m;
    const MoeHead *h = m->h;
    int n = h->n_expert, per = n / h->n_group, t = r->idx[j];
    float *p = r->p + (size_t)j * n, sel[256], group[256];
    k_sigmoid(p, p, n);
    for (int e = 0; e < n; e++)
        sel[e] = p[e] + r->l->bias[e];
    for (int g = 0; g < (int)h->n_group; g++) {
        float a = -INFINITY, b = -INFINITY;
        for (int e = g * per; e < (g + 1) * per; e++)
            if (sel[e] > a)
                b = a, a = sel[e];
            else if (sel[e] > b)
                b = sel[e];
        group[g] = a + b;
    }
    int best[256];
    int ng = k_best(group, h->n_group, h->n_group_used, best);
    float masked[256];
    for (int e = 0; e < n; e++)
        masked[e] = -INFINITY;
    for (int i = 0; i < ng; i++)
        memcpy(masked + best[i] * per, sel + best[i] * per, per * 4);
    int k = k_best(masked, n, h->n_used, best);
    int16_t *chosen = m->chosen + ((size_t)r->li * MOE_BATCH + t) * MAX_USED;
    float sum = 0, *w = m->weight + (size_t)t * MAX_USED;
    for (int i = 0; i < k; i++) {
        chosen[i] = (int16_t)best[i];
        sum += p[best[i]];
    }
    sum = sum > 6.103515625e-5f ? sum : 6.103515625e-5f;
    for (int i = 0; i < k; i++)
        w[i] = p[best[i]] / sum * h->weight_scale;
}

typedef struct { int16_t word, rank; } Use;
typedef struct { int expert, first, n; } Item;    // uses[first .. first + n)

typedef struct {
    Moe *m;
    const Layer *l;
    int li;
    const Item *item;
    const Use *use;
    const Quant *qf;            // input of every word, by its place j
    const int *place;           // word of the batch -> j
} Experts;

// Rows of one expert matrix for all words of q, a piece of the matrix at a time.
static void expert_mat(const Mat *mat, const Quant *q, float *y)
{
    int groups = mat->rows / 4, per = piece_groups(mat, groups);
    for (int g = 0; g < groups; g += per)
        mat_part(mat, g, g + per < groups ? g + per : groups, q, y + 4 * (size_t)g, mat->rows);
}

// one expert for all its words (up to EXPERT_WORDS)
static void expert_item(void *arg, int i, int worker)
{
    Experts *x = arg;
    Moe *m = x->m;
    struct Work *work = &m->work[worker];
    if (!work->expert)
        work->expert = xalloc(sizeof *work->expert);
    ExpertWork *s = work->expert;
    const Item *it = &x->item[i];
    int nin = it->n, e = it->expert % m->h->n_expert;
    const int nblk = DIM / 32, hblk = EXPERT_FF / 32;
    Quant in = { nin, nblk, s->a, s->sa };
    for (int j = 0; j < nin; j++) {             // the words' inputs, side by side
        int at = x->place[x->use[it->first + j].word];
        const int8_t *a = q_at(x->qf, at / 4);
        const float *sa = s_at(x->qf, at / 4);
        int all = x->qf->n - at / 4 * 4, here = nin - (j & ~3);
        all = all < 4 ? all : 4;
        here = here < 4 ? here : 4;
        int8_t *to = q_at(&in, j / 4);
        float *st = s_at(&in, j / 4);
        for (int b = 0; b < nblk; b++) {
            memcpy(to + 32 * (b * here + j % 4), a + 32 * (b * all + at % 4), 32);
            st[b * here + j % 4] = sa[b * all + at % 4];
        }
    }
    const uint8_t *mem = store_mem(m->store, it->expert);
    Mat mat[3];
    for (int k = 0; k < 3; k++) {
        int rows = k < 2 ? EXPERT_FF : DIM, blocks = k < 2 ? nblk : hblk;
        const float16 *off = x->l->exp_off[k];
        mat[k] = (Mat){ T_Q4, rows, blocks * 32, blocks, mem + k * STORE_PART,
                        off ? off + (size_t)e * (rows / 4) * blocks * 4 : NULL };
    }
    expert_mat(&mat[0], &in, s->gate);
    expert_mat(&mat[1], &in, s->up);
    k_silu_mul(s->up, s->gate, s->up, nin * EXPERT_FF);
    Quant mid = { nin, hblk, s->ha, s->hs };
    for (int j = 0; j < nin; j += 4)
        k_quant_rows(s->up + (size_t)j * EXPERT_FF, nin - j < 4 ? nin - j : 4, EXPERT_FF,
                     q_at(&mid, j / 4), s_at(&mid, j / 4));
    // down: a piece of the rows, straight into the words' sums
    int groups = DIM / 4, per = piece_groups(&mat[2], groups);
    for (int g = 0; g < groups; g += per) {
        int last = g + per < groups ? g + per : groups, rows = 4 * (last - g);
        mat_part(&mat[2], g, last, &mid, s->y, rows);
        for (int j = 0; j < nin; j++) {
            Use u = x->use[it->first + j];
            float w = m->weight[(size_t)u.word * MAX_USED + u.rank];
            while (atomic_flag_test_and_set_explicit(&m->busy[u.word], memory_order_acquire))
                ;
            k_fix_add(m->acc + (size_t)u.word * DIM + 4 * g, s->y + (size_t)j * rows, w, rows);
            atomic_flag_clear_explicit(&m->busy[u.word], memory_order_release);
        }
    }
}

// Which words of idx use which expert of layer li, and the scores of those
// experts. Returns the number of experts, their ids in ids.
static int gather(Moe *m, int li, const int *idx, int n, int nw, int *ids,
                  int *count, int *first, Use *use)
{
    int ne = m->h->n_expert, used = m->h->n_used, total = 0, k = 0;
    double add[256] = { 0 };
    memset(count, 0, ne * sizeof *count);
    const int16_t *chosen = m->chosen + (size_t)li * MOE_BATCH * MAX_USED;
    for (int j = 0; j < n; j++)
        for (int r = 0; r < used; r++) {
            int e = chosen[idx[j] * MAX_USED + r];
            if (e >= 0) {
                count[e]++;
                add[e] += pow(0.99, nw - 1 - idx[j]);
            }
        }
    for (int e = 0; e < ne; e++) {
        first[e] = total;
        total += count[e];
        if (count[e]) {
            ids[k++] = li * ne + e;
            store_used(m->store, li * ne + e, add[e], m->clock + nw);
        }
        count[e] = 0;
    }
    for (int j = 0; j < n; j++)
        for (int r = 0; r < used; r++) {
            int e = chosen[idx[j] * MAX_USED + r];
            if (e >= 0)
                use[first[e] + count[e]++] = (Use){ (int16_t)idx[j], (int16_t)r };
        }
    return k;
}

// Tells the store which layers a long pass at layer li has still to come to.
static void layers_ahead(Moe *m, int li, int nw)
{
    int ne = m->h->n_expert, layers = nw > LONG_BATCH ? li + 1 : (int)m->h->n_layer;
    store_ahead(m->store, layers * ne, ne);
}

static void experts(Moe *m, int li, const int *idx, int n, int nw, const Quant *qf,
                    const int *place)
{
    static Use use[MOE_BATCH * MAX_USED];
    static Item item[MOE_BATCH * MAX_USED];
    int ids[256] = { 0 }, count[256], first[256], ready[256];
    int k = gather(m, li, idx, n, nw, ids, count, first, use);
    layers_ahead(m, li, nw);
    for (int at = 0; at < k && !stopped(m); ) {     // rounds: no more experts than room
        int most = m->watched ? ROUND : k;
        int round = store_want(m->store, ids + at, k - at, most), got;
        at += round;
        while ((got = store_ready(m->store, ready)) > 0) {
            int ni = 0;
            for (int i = 0; i < got; i++) {
                int e = ready[i] % m->h->n_expert;
                for (int f = 0; f < count[e]; f += EXPERT_WORDS)
                    item[ni++] = (Item){ ready[i], first[e] + f,
                                         count[e] - f < EXPERT_WORDS ? count[e] - f
                                                                     : EXPERT_WORDS };
            }
            Experts x = { m, &m->layer[li], li, item, use, qf, place };
            if (nw > RAM_WORDS) {
                par(ni, expert_item, &x);
                continue;
            }
            double since = clock_s();
            par_max(ni, expert_item, &x, m->cap_ram);
            m->ram_s += clock_s() - since;
            m->ram_bytes += (double)got * STORE_SLOT;
        }
        store_done(m->store);
    }
    layers_ahead(m, li, 0);
}

typedef struct { Moe *m; const int *idx; const float *shared; } Sum;

static void sum_item(void *arg, int j, int worker)
{
    (void)worker;
    Sum *s = arg;
    int t = s->idx[j];
    float *x = s->m->x + (size_t)t * DIM;
    const int64_t *acc = s->m->acc + (size_t)t * DIM;
    const float *shared = s->shared + (size_t)j * DIM;
    k_fix_out(x, acc, shared, DIM);
}

// the two matrices up, silu(gate), down, for words [at, at + n) of qf
static void dense(const Layer *l, const Quant *qf, int at, int n, float *y)
{
    Piece *p = piece();
    Quant in = { n, qf->nblk, q_at(qf, at / 4), s_at(qf, at / 4) };
    int wide = l->ff_gate.rows;
    float *gate = p->proj, *up = p->proj + (size_t)PIECE * wide;
    mat_run(&l->ff_gate, &in, gate);
    mat_run(&l->ff_up, &in, up);
    k_silu_mul(up, gate, up, n * wide);
    quantize(up, n, wide, &p->qy);
    mat_run(&l->ff_down, &p->qy, y);
}

// The layer's second half for the words idx[0..n) of a batch of nw words.
static void feed_forward(Moe *m, int li, const int *idx, int n, int nw)
{
    static int place[MOE_BATCH];
    const Layer *l = &m->layer[li];
    Piece *p = piece();
    norms(m->normed, m->x, idx, n, l->ffn_norm, m->h->eps);
    Quant qf = { 0, 0, m->qa, m->qs };
    quantize(m->normed, n, DIM, &qf);
    for (int j = 0; j < n; j++)
        place[idx[j]] = j;
    if (l->sparse) {
        static float scores[(size_t)MOE_BATCH * 256];
        Router r = { m, l, idx, li, n, scores };
        int parts = (m->h->n_expert + ROUTE_PART - 1) / ROUTE_PART;
        par((n + ROUTE_WORDS - 1) / ROUTE_WORDS * parts, score_item, &r);
        par(n, route_item, &r);
        for (int j = 0; j < n; j++)
            memset(m->acc + (size_t)idx[j] * DIM, 0, DIM * 8);
        experts(m, li, idx, n, nw, &qf, place);
    }
    for (int at = 0; at < n && !stopped(m); at += PIECE) {
        int part = n - at < PIECE ? n - at : PIECE;
        dense(l, &qf, at, part, p->out);
        if (l->sparse) {
            Sum s = { m, idx + at, p->out };
            par(part, sum_item, &s);
        } else {
            for (int j = 0; j < part; j++) {
                float *x = m->x + (size_t)idx[at + j] * DIM;
                for (int i = 0; i < DIM; i++)
                    x[i] = p->out[(size_t)j * DIM + i] + x[i];
            }
        }
    }
}

// ---- input words ----
static const float *word_vector(Moe *m, int id)
{
    int at = id % CACHE;
    if (m->cache[at].id != id) {
        uint8_t row[EMB_ROW];
        if (id < 0 || id >= (int)m->h->n_vocab)
            die("word %d does not exist", id);
        if (pread(m->gguf, row, sizeof row, m->h->emb_off + (uint64_t)id * EMB_ROW) != sizeof row)
            die("cannot read the input word list");
        for (int b = 0; b < DIM / 32; b++) {
            const uint8_t *q = row + 18 * b;
            float16 h;
            memcpy(&h, q, 2);
            float d = k_f16_to_f32(h), *y = m->cache[at].v + 32 * b;
            for (int i = 0; i < 16; i++) {
                y[i] = d * ((q[2 + i] & 15) - 8);
                y[i + 16] = d * ((q[2 + i] >> 4) - 8);
            }
        }
        m->cache[at].id = id;
    }
    return m->cache[at].v;
}

// ---- one pass ----
static void batch_room(Moe *m, int n)
{
    if (n <= m->cap)
        return;
    int cap = (n + 63) & ~63;
    free(m->x);
    free(m->normed);
    free(m->qa);
    free(m->qs);
    free(m->acc);
    free(m->weight);
    free(m->idx);
    free(m->busy);
    m->x = xalloc((size_t)cap * DIM * 4);
    m->normed = xalloc((size_t)cap * DIM * 4);
    m->qa = xalloc((size_t)cap * DIM);
    m->qs = xalloc((size_t)cap * DIM / 8);
    m->acc = xalloc((size_t)cap * DIM * 8);
    m->weight = xalloc((size_t)cap * MAX_USED * 4);
    m->idx = xalloc((size_t)cap * 4);
    m->busy = xalloc(cap * sizeof *m->busy);
    for (int i = 0; i < cap; i++)
        atomic_flag_clear(&m->busy[i]);
    m->cap = cap;
}

static void thread_free(Moe *m)
{
    for (int i = 0; m->work && i < POOL_MAX; i++) {
        free(m->work[i].expert);
        free(m->work[i].att);
        m->work[i].expert = NULL;
        m->work[i].att = NULL;
    }
}

static void thread_room(Moe *m)
{
    if (!m->work)
        m->work = xzero(POOL_MAX * sizeof *m->work);
}

int moe_forward(MoeCtx *c, const int *words, int nw, const uint8_t *want, float *h)
{
    Moe *m = c->m;
    if (nw <= 0)
        return 0;
    if (nw > MOE_BATCH || c->len + nw > c->max)
        die("too many words");
    par_cap = m->cap_all;
    thread_room(m);
    batch_room(m, nw);
    mem_room(c, c->len + nw);
    double since = clock_s();
    for (int t = 0; t < nw; t++) {
        memcpy(m->x + (size_t)t * DIM, word_vector(m, words[t]), DIM * 4);
        c->words[c->len + t] = words[t];
    }
    m->part_s[PART_WORDS] += clock_s() - since;
    for (int l = 0; l < (int)m->h->n_layer; l++)
        memset(m->chosen + (size_t)l * MOE_BATCH * MAX_USED, 0xff, (size_t)nw * MAX_USED * 2);
    m->last = nw;
    float *probed = m->probe ? xzero((size_t)nw * DIM * 4) : NULL;
    m->probed = probed;

    // a long batch may be told to stop: then the state goes back to this copy
    m->watched = m->stop && nw > LONG_BATCH;
    m->stopped = 0;
    size_t state_bytes = (size_t)c->n_kda * STATE_PART * 4;
    size_t hist_bytes = (size_t)c->n_kda * HIST_PART * 4;
    char *before = NULL;
    if (m->watched) {
        before = xalloc(state_bytes + hist_bytes);
        memcpy(before, c->state, state_bytes);
        memcpy(before + state_bytes, c->hist, hist_bytes);
    }

    static uint8_t none[MOE_BATCH];
    int kda = 0, mla = 0;
    for (int li = 0; li < (int)m->h->n_layer && !stopped(m); li++) {
        // the last layer's work is only for the words whose result is wanted
        int last = li == (int)m->h->n_layer - 1;
        const uint8_t *need = last ? (want ? want : none) : NULL;
        double t0 = clock_s();
        if (m->layer[li].mla)
            mla_layer(c, li, mla++, nw, need);
        else
            kda_layer(c, li, kda++, nw);
        double t1 = clock_s();
        m->part_s[PART_ATTENTION] += t1 - t0;
        if (probed)
            m->probe(m->probe_arg, "attn", li, probed, DIM, nw);
        int n = 0;
        for (int t = 0; t < nw; t++)
            if (!need || need[t])
                m->idx[n++] = t;
        if (n && !stopped(m))
            feed_forward(m, li, m->idx, n, nw);
        double t2 = clock_s();
        m->part_s[PART_MATRIX] += t2 - t1;
        m->layer_s[m->phase][li] += t2 - t0;
        if (m->probe)
            m->probe(m->probe_arg, "out", li, m->x, DIM, nw);
    }
    free(probed);
    m->probed = NULL;
    m->watched = 0;
    if (m->stopped) {
        memcpy(c->state, before, state_bytes);
        memcpy(c->hist, before + state_bytes, hist_bytes);
        free(before);
        return 1;
    }
    free(before);
    c->len += nw;
    m->clock += nw;
    c->has_h = want && want[nw - 1];
    for (int t = 0; want && t < nw; t++)
        if (want[t]) {
            norm(h, m->x + (size_t)t * DIM, m->out_norm, m->h->eps, DIM);
            if (t == nw - 1)
                memcpy(c->last_h, h, sizeof c->last_h);
            h += DIM;
        }
    return 0;
}

typedef struct { const Mat *m; const int8_t *a; const float *sa; float *y; } List;

static void list_item(void *arg, int item, int worker)
{
    (void)worker;
    List *l = arg;
    int groups = l->m->rows / 4, last = (item + 1) * 256 < groups ? (item + 1) * 256 : groups;
    for (int g = item * 256; g < last; g++)
        mat_group(l->m, g, l->a, l->sa, NULL, 1, l->y + 4 * (size_t)g);
}

void moe_scores(Moe *m, const float *h, float *out)
{
    int8_t a[DIM];
    float sa[DIM / 32];
    double since = clock_s();
    k_quant_rows(h, 1, DIM, a, sa);
    List l = { &m->output, a, sa, out };
    par_max((m->output.rows / 4 + 255) / 256, list_item, &l, m->cap_ram);
    double sec = clock_s() - since;
    m->part_s[PART_EXACT] += sec;
    m->ram_s += sec;
    m->ram_bytes += (double)m->output.rows * m->output.cols;
}

void moe_score_words(Moe *m, const float *h, const int *id, int n, float *out)
{
    int8_t a[DIM];
    float sa[DIM / 32], four[4];
    k_quant_rows(h, 1, DIM, a, sa);
    for (int i = 0, last = -1; i < n; i++) {
        if (id[i] / 4 != last) {        // 4 words are one calculation
            last = id[i] / 4;
            mat_group(&m->output, last, a, sa, NULL, 1, four);
        }
        out[i] = four[id[i] % 4];
    }
}

// ---- the short output list ----
static void list_time(Moe *m, int part, double since, long bytes)
{
    double sec = clock_s() - since;
    m->part_s[part] += sec;
    m->ram_s += sec;
    m->ram_bytes += bytes;
}

int moe_sketch_best(Moe *m, int k)
{
    if (!m->list)
        return 0;
    if (k > 0)
        moe_list_best(m->list, k);
    return moe_list_k(m->list);
}

void moe_sketch(Moe *m, const float *h, int nh)
{
    double since = clock_s();
    long bytes = moe_list_pass(m->list, h, nh, m->cap_ram);
    list_time(m, PART_SKETCH, since, bytes);
}

int moe_sketch_pick(Moe *m, int t, const uint8_t *allow, int *id, float *score)
{
    double since = clock_s();
    long bytes = 0;
    int n = moe_list_pick(m->list, t, allow, id, score, &bytes);
    list_time(m, PART_EXACT, since, bytes);
    return n;
}

// ---- chat memory ----
MoeCtx *moe_ctx_new(Moe *m, int max_words)
{
    MoeCtx *c = xzero(sizeof *c);
    c->m = m;
    c->max = max_words;
    c->others = MARKS - 1;
    for (int l = 0; l < (int)m->h->n_layer; l++)
        if (m->layer[l].mla)
            c->n_mla++;
        else
            c->n_kda++;
    c->words = xalloc((size_t)max_words * 4);
    c->state = xzero((size_t)c->n_kda * STATE_PART * 4);
    c->hist = xzero((size_t)c->n_kda * HIST_PART * 4);
    return c;
}

int moe_ctx_len(const MoeCtx *c) { return c->len; }

const int *moe_ctx_words(const MoeCtx *c) { return c->words; }

static void mark_free(Mark *k)
{
    free(k->state);
    free(k->hist);
    memset(k, 0, sizeof *k);
}

void moe_ctx_drop(MoeCtx *c)
{
    for (int i = 0; i < MARKS; i++)
        mark_free(&c->mark[i]);
    for (int l = 0; l < c->n_mla; l++) {
        free(c->mem[l].k);
        free(c->mem[l].s);
    }
    memset(c->mem, 0, sizeof c->mem);
    free(c->words);
    free(c->state);
    free(c->hist);
    c->words = NULL;
    c->state = c->hist = NULL;
    c->len = c->max = c->mem_cap = c->has_h = 0;
}

long moe_ctx_bytes(const MoeCtx *c)
{
    if (!c->state)
        return 0;
    long state = ((long)STATE_PART + HIST_PART) * 4 * c->n_kda, marks = 0;
    for (int i = 0; i < MARKS; i++)
        marks += c->mark[i].state != NULL;
    return state * (1 + marks) + 4L * c->max + (long)c->mem_cap * (KEY + 8) * c->n_mla;
}

static size_t state_size(const MoeCtx *c) { return (size_t)c->n_kda * STATE_PART * 4; }
static size_t hist_size(const MoeCtx *c) { return (size_t)c->n_kda * HIST_PART * 4; }

// the mark at length n, -1: none
static int mark_at(const MoeCtx *c, int n)
{
    for (int i = 0; i < MARKS; i++)
        if (c->mark[i].state && c->mark[i].len == n)
            return i;
    return -1;
}

static void mark_take(MoeCtx *c, Mark *k)
{
    if (!k->state) {
        k->state = xalloc(state_size(c));
        k->hist = xalloc(hist_size(c));
    }
    memcpy(k->state, c->state, state_size(c));
    memcpy(k->hist, c->hist, hist_size(c));
    k->len = c->len;
    k->has_h = c->has_h;
    memcpy(k->h, c->last_h, sizeof k->h);
    k->made = ++c->made;
}

// the oldest of the marks besides the beginning, 0: none; n: how many there are
static int oldest_other(const MoeCtx *c, int *n)
{
    int at = 0;
    *n = 0;
    for (int i = 1; i < MARKS; i++)
        if (c->mark[i].state) {
            ++*n;
            if (!at || c->mark[i].made < c->mark[at].made)
                at = i;
        }
    return at;
}

void moe_ctx_keep_others(MoeCtx *c, int n)
{
    int have, at;
    c->others = n < 0 ? 0 : n > MARKS - 1 ? MARKS - 1 : n;
    while ((at = oldest_other(c, &have)) && have > c->others)
        mark_free(&c->mark[at]);
}

void moe_ctx_mark(MoeCtx *c)
{
    if (!c->state || !c->len)
        return;
    int at = mark_at(c, c->len);
    if (at >= 0) {
        if (c->has_h || !c->mark[at].has_h)
            mark_take(c, &c->mark[at]);
        return;
    }
    if (!c->others)
        return;
    int have, old = oldest_other(c, &have);
    if (have >= c->others)                  // the oldest makes way
        at = old;
    else
        for (at = 1; c->mark[at].state; at++)
            ;
    mark_take(c, &c->mark[at]);
}

void moe_ctx_mark_begin(MoeCtx *c, int n)
{
    if (!c->state || n <= 0 || (c->mark[0].state && c->mark[0].len == n))
        return;
    int at = mark_at(c, n);
    if (at > 0) {                           // it was one of the others
        mark_free(&c->mark[0]);
        c->mark[0] = c->mark[at];
        memset(&c->mark[at], 0, sizeof c->mark[at]);
    } else if (n == c->len) {
        mark_take(c, &c->mark[0]);
    }
}

int moe_ctx_begin(const MoeCtx *c) { return c->mark[0].state ? c->mark[0].len : 0; }

// a chat as it was after n words
typedef struct {
    int n, has_h;
    float *state, *hist, *h;
} At;

static int at_length(const MoeCtx *c, int n, At *a)
{
    int i = mark_at(c, n);
    if (c->state && n == c->len)
        *a = (At){ n, c->has_h, c->state, c->hist, (float *)c->last_h };
    else if (i >= 0 && n <= c->len)
        *a = (At){ n, c->mark[i].has_h, c->mark[i].state, c->mark[i].hist, (float *)c->mark[i].h };
    else
        return 0;
    return 1;
}

int moe_ctx_last(const MoeCtx *c, int n, float *h)
{
    At a;
    if (n <= 0 || !at_length(c, n, &a) || !a.has_h)
        return 0;
    if (h)
        memcpy(h, a.h, DIM * 4);
    return 1;
}

int moe_ctx_copy(const MoeCtx *from, MoeCtx *to, int n)
{
    At a;
    if (from == to || !to->state || n <= 0 || n > to->max || !at_length(from, n, &a))
        return 0;
    for (int i = 0; i < MARKS; i++)
        mark_free(&to->mark[i]);
    mem_room(to, n);
    memcpy(to->words, from->words, (size_t)n * 4);
    memcpy(to->state, a.state, state_size(to));
    memcpy(to->hist, a.hist, hist_size(to));
    memcpy(to->last_h, a.h, sizeof to->last_h);
    for (int l = 0; l < to->n_mla; l++) {
        memcpy(to->mem[l].k, from->mem[l].k, (size_t)n * KEY);
        memcpy(to->mem[l].s, from->mem[l].s, (size_t)n * 8);
    }
    to->has_h = a.has_h;
    to->len = n;
    moe_ctx_mark_begin(to, n);
    return 1;
}

int moe_ctx_keeps(const MoeCtx *c, int n)
{
    if (c->len <= n)
        return c->len;
    int best = 0;
    for (int i = 0; i < MARKS; i++)
        if (c->mark[i].state && c->mark[i].len <= n && c->mark[i].len > best)
            best = c->mark[i].len;
    return best;
}

int moe_ctx_rewind(MoeCtx *c, int n)
{
    int k = moe_ctx_keeps(c, n);
    if (!c->state || k == c->len)
        return k;
    if (!k) {
        memset(c->state, 0, state_size(c));
        memset(c->hist, 0, hist_size(c));
    }
    c->has_h = 0;
    for (int i = 0; i < MARKS; i++) {
        Mark *mk = &c->mark[i];
        if (mk->state && k && mk->len == k) {
            memcpy(c->state, mk->state, state_size(c));
            memcpy(c->hist, mk->hist, hist_size(c));
            memcpy(c->last_h, mk->h, sizeof c->last_h);
            c->has_h = mk->has_h;
        } else if (mk->state && mk->len > k) {
            mark_free(mk);              // those words are gone
        }
    }
    c->len = k;
    return k;
}

typedef struct {
    char magic[8];
    uint32_t n, n_kda, n_mla, has_h;
    uint64_t model;             // which prepared file it was made with
} SaveHead;

// the parts of a chat of a->n words, written or read
static int ctx_io(const MoeCtx *c, FILE *f, const At *a, int write)
{
    struct { void *p; size_t n; } part[4 + 2 * MOE_LAYERS];
    int np = 0;
    size_t n = a->n;
    part[np].p = c->words, part[np++].n = n * 4;
    part[np].p = a->state, part[np++].n = state_size(c);
    part[np].p = a->hist, part[np++].n = hist_size(c);
    part[np].p = a->h, part[np++].n = DIM * 4;
    for (int l = 0; l < c->n_mla; l++) {
        part[np].p = c->mem[l].k, part[np++].n = n * KEY;
        part[np].p = c->mem[l].s, part[np++].n = n * 8;
    }
    for (int i = 0; i < np; i++)
        if (part[i].n && (write ? fwrite(part[i].p, 1, part[i].n, f)
                                : fread(part[i].p, 1, part[i].n, f)) != part[i].n)
            return -1;
    return 0;
}

int moe_ctx_save(const MoeCtx *c, int n, const char *file)
{
    At a;
    if (!c->state || !at_length(c, n, &a))
        return -1;
    FILE *f = fopen(file, "wb");
    if (!f)
        return -1;
    SaveHead h = { "SMELCH2", n, c->n_kda, c->n_mla, a.has_h, c->m->id };
    int bad = fwrite(&h, sizeof h, 1, f) != 1 || ctx_io(c, f, &a, 1);
    return fclose(f) || bad ? -1 : 0;
}

// A wrong or short file leaves the chat as it was; one that then cannot be read
// to its end leaves it empty.
int moe_ctx_load(MoeCtx *c, const char *file)
{
    if (!c->state)
        return -1;
    FILE *f = fopen(file, "rb");
    if (!f)
        return -1;
    SaveHead h;
    struct stat st;
    int bad = fread(&h, sizeof h, 1, f) != 1 || memcmp(h.magic, "SMELCH2", 8) ||
              h.model != c->m->id || h.n > (uint32_t)c->max ||
              h.n_kda != (uint32_t)c->n_kda || h.n_mla != (uint32_t)c->n_mla ||
              fstat(fileno(f), &st) ||
              (uint64_t)st.st_size != sizeof h + 4ull * h.n + state_size(c) + hist_size(c) +
                  DIM * 4 + (uint64_t)c->n_mla * h.n * (KEY + 8);
    if (!bad) {
        for (int i = 0; i < MARKS; i++)
            mark_free(&c->mark[i]);
        mem_room(c, h.n);
        At a = { h.n, h.has_h, c->state, c->hist, c->last_h };
        bad = ctx_io(c, f, &a, 0);
        c->len = bad ? 0 : h.n;
        c->has_h = !bad && h.has_h;
        if (bad) {
            memset(c->state, 0, state_size(c));
            memset(c->hist, 0, hist_size(c));
        } else {
            moe_ctx_mark_begin(c, c->len);
        }
    }
    fclose(f);
    return bad ? -1 : 0;
}

// ---- opening ----
static const SmeTensor *lookup(const Moe *m, const char *name)
{
    for (uint32_t i = 0; i < m->h->n_tensor; i++)
        if (!strncmp(m->tab[i].name, name, sizeof m->tab[i].name))
            return &m->tab[i];
    return NULL;
}

static const SmeTensor *need(const Moe *m, int l, const char *part)
{
    char name[64];
    snprintf(name, sizeof name, "%d.%s", l, part);
    const SmeTensor *t = lookup(m, name);
    if (!t)
        die("tensor %s is missing in the model file", name);
    if (t->off > m->size || t->size > m->size - t->off)
        die("the model file is cut off");
    return t;
}

static const float *floats(const Moe *m, int l, const char *part, size_t n)
{
    const SmeTensor *t = need(m, l, part);
    if (t->type != T_F32 || t->size != n * 4)
        die("tensor %d.%s has another shape", l, part);
    return (const float *)(m->map + t->off);
}

static Mat matrix(const Moe *m, int l, const char *part, int rows, int cols)
{
    const SmeTensor *t = need(m, l, part);
    size_t group = (size_t)cols / 32 * (t->type == T_Q8 ? 136 : 72);
    if ((t->type != T_Q4 && t->type != T_Q8) || t->rows != (uint32_t)rows ||
        t->cols != (uint32_t)cols || t->size != rows / 4 * group)
        die("tensor %d.%s has another shape", l, part);
    Mat r = { t->type, rows, cols, cols / 32, m->map + t->off, NULL };
    char name[64];
    snprintf(name, sizeof name, "%d.%s.off", l, part);
    const SmeTensor *off = lookup(m, name);
    if (off)
        r.off = (const float16 *)(m->map + off->off);
    return r;
}

static void layer_open(Moe *m, int l)
{
    const MoeHead *h = m->h;
    Layer *y = &m->layer[l];
    y->mla = h->mla_mask >> l & 1;
    y->sparse = l >= (int)h->n_dense;
    y->attn_norm = floats(m, l, "attn_norm", DIM);
    y->ffn_norm = floats(m, l, "ffn_norm", DIM);
    if (y->mla) {
        y->q_a = matrix(m, l, "attn_q_a", h->q_rank, DIM);
        y->q_a_norm = floats(m, l, "attn_q_a_norm", h->q_rank);
        y->q_b = matrix(m, l, "attn_q_b", HEADS * h->qk_dim, h->q_rank);
        y->kv_a = matrix(m, l, "attn_kv_a_mqa", KEY, DIM);
        y->kv_norm = floats(m, l, "attn_kv_a_norm", KV);
        y->k_b = matrix(m, l, "attn_k_b", HEADS * KV, QK_NOPE);
        y->v_b = matrix(m, l, "attn_v_b", HEADS * V_HEAD, KV);
        y->gate = matrix(m, l, "attn_gate", HEADS, DIM);
        y->out = matrix(m, l, "attn_output", DIM, HEADS * V_HEAD);
    } else {
        y->conv[0] = floats(m, l, "ssm_conv1d_q", 4 * INNER);
        y->conv[1] = floats(m, l, "ssm_conv1d_k", 4 * INNER);
        y->conv[2] = floats(m, l, "ssm_conv1d_v", 4 * INNER);
        y->q = matrix(m, l, "attn_q", INNER, DIM);
        y->k = matrix(m, l, "attn_k", INNER, DIM);
        y->v = matrix(m, l, "attn_v", INNER, DIM);
        y->fa = matrix(m, l, "ssm_f_a", INNER, DIM);
        y->dt = floats(m, l, "ssm_dt.bias", INNER);
        y->a = floats(m, l, "ssm_a", HEADS);
        y->beta = floats(m, l, "ssm_beta", (size_t)HEADS * DIM);
        y->ga = matrix(m, l, "ssm_g_a", INNER, DIM);
        y->o_norm = floats(m, l, "ssm_norm", KDA);
        y->out = matrix(m, l, "attn_output", DIM, INNER);
    }
    if (!y->sparse) {
        y->ff_gate = matrix(m, l, "ffn_gate", h->ff_dense, DIM);
        y->ff_up = matrix(m, l, "ffn_up", h->ff_dense, DIM);
        y->ff_down = matrix(m, l, "ffn_down", DIM, h->ff_dense);
        return;
    }
    y->router = floats(m, l, "ffn_gate_inp", (size_t)h->n_expert * DIM);
    y->bias = floats(m, l, "exp_probs_b.bias", h->n_expert);
    y->ff_gate = matrix(m, l, "ffn_gate_shexp", h->ff_shared, DIM);
    y->ff_up = matrix(m, l, "ffn_up_shexp", h->ff_shared, DIM);
    y->ff_down = matrix(m, l, "ffn_down_shexp", DIM, h->ff_shared);
    static const char *const off[3] = { "ffn_gate_exps.off", "ffn_up_exps.off",
                                        "ffn_down_exps.off" };
    for (int i = 0; i < 3; i++)
        if (h->exp_q41[l][i])
            y->exp_off[i] = (const float16 *)(m->map + need(m, l, off[i])->off);
}

// the GGUF with the experts: where it was, or beside the prepared file
static int find_gguf(const MoeHead *h, const char *path, char *out, size_t max)
{
    struct stat st;
    snprintf(out, max, "%s", h->gguf);
    if (!stat(out, &st) && (uint64_t)st.st_size == h->gguf_size)
        return 1;
    const char *base = strrchr(h->gguf, '/'), *dir = strrchr(path, '/');
    snprintf(out, max, "%.*s%s", dir ? (int)(dir - path + 1) : 0, path, base ? base + 1 : h->gguf);
    return !stat(out, &st) && (uint64_t)st.st_size == h->gguf_size;
}

static void use_load(Moe *m, int n)
{
    FILE *f = fopen(m->use_path, "rb");
    if (!f)
        return;
    char magic[8];
    uint64_t model;
    double *score = xalloc(n * sizeof *score);
    if (fread(magic, 1, 8, f) == 8 && !memcmp(magic, "SMEUSE1", 8) &&
        fread(&model, 8, 1, f) == 1 && model == m->h->gguf_size &&
        fread(score, 8, n, f) == (size_t)n)
        store_set_scores(m->store, score, m->clock);
    free(score);
    fclose(f);
}

void moe_use_save(Moe *m)
{
    int n = m->h->n_layer * m->h->n_expert;
    double *score = xalloc(n * sizeof *score);
    store_scores(m->store, m->clock, score);
    size_t len = strlen(m->use_path) + 8;
    char *tmp = xalloc(len);
    snprintf(tmp, len, "%s.part", m->use_path);
    FILE *f = fopen(tmp, "wb");
    if (f) {
        int bad = fwrite("SMEUSE1", 1, 8, f) != 8 || fwrite(&m->h->gguf_size, 8, 1, f) != 1 ||
                  fwrite(score, 8, n, f) != (size_t)n;
        if (fclose(f) || bad || rename(tmp, m->use_path))
            remove(tmp);
    }
    free(tmp);
    free(score);
}

static void store_start(Moe *m)
{
    static const int rows[3] = { EXPERT_FF, EXPERT_FF, DIM }, cols[3] = { DIM, DIM, EXPERT_FF };
    m->store = store_open(m->gguf_path, m->h->n_layer * m->h->n_expert, m->exp_at, m->exp_type,
                          rows, cols);
    if (m->loaders != 2)
        store_loaders(m->store, m->loaders);
    if (m->room >= 0)
        store_room(m->store, m->room);
}

Moe *moe_open(const char *path)
{
    Moe *m = xzero(sizeof *m);
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < (off_t)sizeof(MoeHead)) {
        fprintf(stderr, "sme: cannot open %s\n", path);
        return NULL;
    }
    m->size = st.st_size;
    void *map = mmap(NULL, m->size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED)
        return NULL;
    m->map = map;
    m->h = map;
    const MoeHead *h = m->h;
    if (memcmp(h->magic, MOE_MAGIC, 8) || h->table_off > m->size ||
        h->n_tensor > (m->size - h->table_off) / sizeof(SmeTensor) || h->width != DIM ||
        h->n_layer > MOE_LAYERS || h->n_head != HEADS || h->kda_dim != KDA ||
        h->n_expert > 256 || h->n_used > MAX_USED || h->kv_rank != KV || h->rope_dim != ROPE ||
        h->qk_dim != QK_NOPE + ROPE || h->v_dim != V_HEAD || h->q_rank != 256 ||
        h->ff_expert != EXPERT_FF || h->ff_shared != 512 || h->ff_dense > 4608) {
        fprintf(stderr, "sme: %s is not a converted model of this kind\n", path);
        return NULL;
    }
    m->tab = (const SmeTensor *)(m->map + h->table_off);
    for (int l = 0; l < (int)h->n_layer; l++)
        layer_open(m, l);
    const SmeTensor *t = lookup(m, "output_norm"), *o = lookup(m, "output");
    if (!t || !o || o->type != T_Q8 || o->cols != DIM || o->rows != h->n_vocab)
        die("the model file has no output");
    m->out_norm = (const float *)(m->map + t->off);
    m->output = (Mat){ T_Q8, (int)o->rows, DIM, DIM / 32, m->map + o->off, NULL };
    m->list = moe_list_open(m->tab, h->n_tensor, m->map, m->size);

    char gguf[1024];
    if (!find_gguf(h, path, gguf, sizeof gguf)) {
        fprintf(stderr, "sme: the source file %s is missing or has another size\n", h->gguf);
        return NULL;
    }
    m->gguf = open(gguf, O_RDONLY);
    if (m->gguf < 0)
        return NULL;
    int n = h->n_layer * h->n_expert;
    uint64_t *off = xzero((size_t)MOE_LAYERS * 256 * 3 * 8);
    uint8_t *q41 = xzero((size_t)MOE_LAYERS * 256 * 3);
    for (int l = h->n_dense; l < (int)h->n_layer; l++)
        for (int e = 0; e < (int)h->n_expert; e++)
            for (int i = 0; i < 3; i++) {
                int at = (l * h->n_expert + e) * 3 + i;
                int rows = i < 2 ? EXPERT_FF : DIM, cols = i < 2 ? DIM : EXPERT_FF;
                q41[at] = h->exp_q41[l][i];
                off[at] = h->exp_off[l][i] +
                          (uint64_t)e * rows * (cols / 32) * (q41[at] ? 20 : 18);
            }
    m->gguf_path = strdup(gguf);
    m->exp_at = off;
    m->exp_type = q41;
    m->loaders = 2;
    m->room = -1;
    m->cap_all = m->cap_ram = POOL_MAX;
    store_start(m);
    // which prepared file this is: its size, head and tensor table
    uint64_t id = 0xcbf29ce484222325ull ^ m->size;
    for (size_t i = 0; i < sizeof *h; i++)
        id = (id ^ m->map[i]) * 0x100000001b3ull;
    for (size_t i = 0; i < h->n_tensor * sizeof(SmeTensor); i++)
        id = (id ^ m->map[h->table_off + i]) * 0x100000001b3ull;
    m->id = id;

    m->cache = xalloc(CACHE * sizeof *m->cache);
    for (int i = 0; i < CACHE; i++)
        m->cache[i].id = -1;
    m->chosen = xalloc((size_t)h->n_layer * MOE_BATCH * MAX_USED * 2);
    size_t len = strlen(path) + 8;
    m->use_path = xalloc(len);
    snprintf(m->use_path, len, "%s.use", path);
    use_load(m, n);
    return m;
}

void moe_close(Moe *m)
{
    moe_list_close(m->list);
    store_close(m->store);
    close(m->gguf);
    munmap((void *)m->map, m->size);
    thread_free(m);
    free(m->work);
    free(m->x);
    free(m->normed);
    free(m->qa);
    free(m->qs);
    free(m->acc);
    free(m->weight);
    free(m->idx);
    free(m->busy);
    free(m->chosen);
    free(m->cache);
    free(m->use_path);
    free(m->gguf_path);
    free(m->exp_at);
    free(m->exp_type);
    free(m);
}

int moe_vocab(const Moe *m) { return m->h->n_vocab; }

int moe_width(const Moe *m) { return m->h->width; }

void moe_loaders(Moe *m, int n)
{
    if (n != m->loaders)
        store_loaders(m->store, m->loaders = n);
}

void moe_room(Moe *m, long bytes) { store_room(m->store, m->room = bytes); }

void moe_warm(Moe *m) { store_warm(m->store); }

int moe_warming(Moe *m) { return store_warming(m->store); }

void moe_stats(Moe *m, MoeStats *s)
{
    store_counts(m->store, &s->loads, &s->bytes, &s->wait_s, &s->in_ram, &s->slots);
    s->loads += m->carry.loads;
    s->bytes += m->carry.bytes;
    s->wait_s += m->carry.wait_s;
    memset(&m->carry, 0, sizeof m->carry);
}

// The buffers of a long batch go back; the next pass makes what it needs.
void moe_trim(Moe *m)
{
    thread_free(m);
    if (m->cap <= LONG_BATCH)
        return;
    free(m->x), free(m->normed), free(m->qa), free(m->qs), free(m->acc);
    free(m->weight), free(m->idx), free(m->busy);
    m->x = m->normed = NULL;
    m->qa = NULL;
    m->qs = NULL;
    m->acc = NULL;
    m->weight = NULL;
    m->idx = NULL;
    m->busy = NULL;
    m->cap = 0;
}

// Everything that can be had again goes back. The store is closed and opened
// again for that; the scores of the experts are carried over.
void moe_quiet(Moe *m)
{
    moe_use_save(m);
    int n = m->h->n_layer * m->h->n_expert;
    double *score = xalloc(n * sizeof *score);
    store_scores(m->store, m->clock, score);
    MoeStats s;
    moe_stats(m, &s);
    m->carry = s;
    store_close(m->store);
    store_start(m);
    store_set_scores(m->store, score, m->clock);
    free(score);
    moe_trim(m);
    madvise((void *)m->map, m->size, MADV_PAGEOUT);
    posix_fadvise(m->gguf, 0, 0, POSIX_FADV_DONTNEED);
}

void moe_wake(Moe *m)
{
    madvise((void *)m->map, m->size, MADV_WILLNEED);
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < m->size; i += 4096)
        sink ^= m->map[i];
    moe_warm(m);
}

void moe_tile(int kb) { tile_bytes = kb > 0 ? (long)kb << 10 : TILE; }
int moe_tile_kb(void) { return (int)(tile_bytes >> 10); }
void moe_floats(int on) { exact_from = on ? 0 : EXACT_FROM; }

void moe_stop_when(Moe *m, moe_stop_fn fn, void *arg)
{
    m->stop = fn;
    m->stop_arg = arg;
}

void moe_caps(Moe *m, int all, int ram)
{
    m->cap_all = all > 0 && all < POOL_MAX ? all : POOL_MAX;
    m->cap_ram = ram > 0 && ram < POOL_MAX ? ram : POOL_MAX;
    par_cap = m->cap_all;
}

void moe_ram_work(Moe *m, double *sec, double *bytes)
{
    *sec = m->ram_s;
    *bytes = m->ram_bytes;
    m->ram_s = m->ram_bytes = 0;
}

void moe_phase(Moe *m, int writing) { m->phase = writing; }

void moe_times(Moe *m, double *parts, double *layers)
{
    if (parts) {
        memcpy(parts, m->part_s, sizeof m->part_s);
        memset(m->part_s, 0, sizeof m->part_s);
    }
    if (layers) {
        memcpy(layers, m->layer_s, sizeof m->layer_s);
        memset(m->layer_s, 0, sizeof m->layer_s);
    }
}

const MoeHead *moe_head(const Moe *m) { return m->h; }

const void *moe_tok_block(const Moe *m)
{
    return m->h->tok_size && m->h->tok_off < m->size && m->h->tok_size <= m->size - m->h->tok_off
               ? m->map + m->h->tok_off : NULL;
}

// ---- for tests ----
void moe_probe(Moe *m, moe_probe_fn fn, void *arg)
{
    m->probe = fn;
    m->probe_arg = arg;
}

void moe_chosen(Moe *m, int16_t *e)
{
    int used = m->h->n_used;
    for (int l = 0; l < (int)m->h->n_layer; l++)
        for (int t = 0; t < m->last; t++)
            memcpy(e + ((size_t)l * m->last + t) * used,
                   m->chosen + ((size_t)l * MOE_BATCH + t) * MAX_USED, used * 2);
}

void moe_replay(Moe *m, const int16_t *e, int nw)
{
    int ne = m->h->n_expert, used = m->h->n_used, sparse = m->h->n_layer - m->h->n_dense;
    for (int s = 0; s < sparse; s++) {
        layers_ahead(m, m->h->n_dense + s, nw);
        int li = m->h->n_dense + s, ids[256], ready[256], k = 0;
        double add[256] = { 0 };
        for (int t = 0; t < nw; t++)
            for (int r = 0; r < used; r++) {
                int x = e[((size_t)s * nw + t) * used + r];
                if (x >= 0 && x < ne)
                    add[x] += pow(0.99, nw - 1 - t);
            }
        for (int x = 0; x < ne; x++)
            if (add[x] > 0) {
                ids[k++] = li * ne + x;
                store_used(m->store, li * ne + x, add[x], m->clock + nw);
            }
        int most = nw > LONG_BATCH ? ROUND : k;     // as with a stop to look for
        for (int at = 0; at < k; ) {
            at += store_want(m->store, ids + at, k - at, most);
            while (store_ready(m->store, ready) > 0)
                ;
            store_done(m->store);
        }
        layers_ahead(m, li, 0);
    }
    m->clock += nw;
}
