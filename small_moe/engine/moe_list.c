// The sketch of the output list (made by w_sketch in convert.c), for the model
// with experts. The rows themselves are the q8x4 matrix "output".
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"
#include "moe.h"
#include "moe_list.h"
#include "pool.h"

#define DIM 1536
#define PLACES (DIM / 4)        // nibble places of the signs
#define SK_DIM 32               // main directions
#define NBLK (DIM / 32)
#define GROUP_BYTES (NBLK * 136)        // 4 rows of the list: weights, scales
#define CHUNK 64                // groups of K_GROUP words of one piece
#define FULL_PIECE 256          // row groups of one piece of the full list

typedef struct { int8_t a[DIM]; float sa[NBLK]; } Query;    // a state as the rows take it

struct MoeList {
    const uint8_t *rows;                        // q8x4
    const float *basis, *sign, *f;
    const uint8_t *bits, *p;
    int vocab, k;
    // the last pass
    int nh;
    Query q[MOE_LIST_STATES];
    uint8_t tab[MOE_LIST_STATES * PLACES * 16];
    int8_t up[MOE_LIST_STATES * SK_DIM];        // the state along the basis
    float up_s[MOE_LIST_STATES], inv[MOE_LIST_STATES], off[MOE_LIST_STATES];
    float *est;                                 // [MOE_LIST_STATES][vocab]
    float *only;                                // [vocab]: estimates of allowed words
};

// ---- pieces from a shared counter, as moe.c does it ----
typedef void (*item_fn)(void *arg, int item);
typedef struct { item_fn fn; void *arg; int n; atomic_int next; } Job;

static void job_run(void *arg, int id, int n)
{
    (void)id;
    (void)n;
    Job *j = arg;
    int i;
    while ((i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->n)
        j->fn(j->arg, i);
}

static void par(int n, item_fn fn, void *arg, int cap)
{
    Job j = { fn, arg, n, 0 };
    if (n <= 1 || pool_size() == 1 || cap < 2) {
        for (int i = 0; i < n; i++)
            fn(arg, i);
        return;
    }
    pool_run_any(job_run, &j, cap);
}

// ---- open ----
// the values of an entry, NULL if it is missing or not of this form
static const uint8_t *part(const SmeTensor *tab, int n, const uint8_t *map, size_t size,
                           const char *name, int type, size_t bytes)
{
    for (int i = 0; i < n; i++)
        if (!strncmp(tab[i].name, name, sizeof tab[i].name))
            return (int)tab[i].type == type && tab[i].size == bytes && tab[i].off <= size &&
                   bytes <= size - tab[i].off ? map + tab[i].off : NULL;
    return NULL;
}

static int rows_of(const SmeTensor *tab, int n, const char *name)
{
    for (int i = 0; i < n; i++)
        if (!strncmp(tab[i].name, name, sizeof tab[i].name))
            return (int)tab[i].rows;
    return 0;
}

MoeList *moe_list_open(const SmeTensor *tab, int n_tensor, const uint8_t *map, size_t size)
{
    int vocab = rows_of(tab, n_tensor, "output");
    if (vocab <= 0 || vocab % K_GROUP || !rows_of(tab, n_tensor, "sk.bits"))
        return NULL;
    size_t v = vocab;
    MoeList l = { 0 };
    l.vocab = vocab;
    l.rows = part(tab, n_tensor, map, size, "output", T_Q8, v / 4 * GROUP_BYTES);
    l.basis = (const float *)part(tab, n_tensor, map, size, "sk.basis", T_F32, (size_t)SK_DIM * DIM * 4);
    l.sign = (const float *)part(tab, n_tensor, map, size, "sk.signs", T_F32, (size_t)2 * DIM * 4);
    l.f = (const float *)part(tab, n_tensor, map, size, "sk.f", T_F32, v * 4);
    l.bits = part(tab, n_tensor, map, size, "sk.bits", T_RAW, v / K_GROUP * PLACES * 16);
    l.p = part(tab, n_tensor, map, size, "sk.p", T_Q4, v / 4 * 72);
    if (!l.rows || !l.basis || !l.sign || !l.f || !l.bits || !l.p) {
        fprintf(stderr, "sme: the sketch does not fit this model, the whole list is read\n");
        return NULL;
    }
    MoeList *r = malloc(sizeof *r);
    float *est = malloc(v * 4 * MOE_LIST_STATES), *only = malloc(v * 4);
    if (!r || !est || !only) {
        free(r);
        free(est);
        free(only);
        return NULL;
    }
    *r = l;
    r->est = est;
    r->only = only;
    moe_list_best(r, MOE_LIST_BEST);
    return r;
}

void moe_list_close(MoeList *l)
{
    if (!l)
        return;
    free(l->est);
    free(l->only);
    free(l);
}

void moe_list_best(MoeList *l, int k) { l->k = k < 1 ? 1 : k > l->vocab ? l->vocab : k; }
int moe_list_k(const MoeList *l) { return l->k; }
int moe_list_vocab(const MoeList *l) { return l->vocab; }

// ---- exact scores ----
static void query(const float *h, Query *q) { k_quant_rows(h, 1, DIM, q->a, q->sa); }

// 4 rows of the list, the same call as for the full list: the same bits
static void group_scores(const uint8_t *rows, long g, const Query *q, float *four)
{
    const uint8_t *w = rows + (size_t)g * GROUP_BYTES;
    k_q8_gemm(NBLK, w, (const float16 *)(w + NBLK * 128), q->a, q->sa, 1, four, 1024);
}

// Words of one group share its calculation (the 4 rows lie in the same cache
// lines, so one row alone would read as much). Returns the groups read.
static long scores_of(const MoeList *l, const Query *q, const int *id, int n, float *out)
{
    float four[4];
    long last = -1, groups = 0;
    for (int i = 0; i < n; i++) {
        long g = id[i] / 4;
        if (g != last) {
            group_scores(l->rows, g, q, four);
            last = g;
            groups++;
        }
        out[i] = four[id[i] % 4];
    }
    return groups;
}

long moe_list_exact(const MoeList *l, const float *h, const int *id, int n, float *out)
{
    Query q;
    query(h, &q);
    return scores_of(l, &q, id, n, out) * GROUP_BYTES;
}

typedef struct { const MoeList *l; const Query *q; float *y; } Full;

static void full_item(void *arg, int item)
{
    Full *f = arg;
    int groups = f->l->vocab / 4;
    int last = (item + 1) * FULL_PIECE < groups ? (item + 1) * FULL_PIECE : groups;
    for (int g = item * FULL_PIECE; g < last; g++)
        group_scores(f->l->rows, g, f->q, f->y + 4 * (size_t)g);
}

long moe_list_full(const MoeList *l, const float *h, float *out, int cap)
{
    Query q;
    query(h, &q);
    Full f = { l, &q, out };
    par((l->vocab / 4 + FULL_PIECE - 1) / FULL_PIECE, full_item, &f, cap);
    return (long)(l->vocab / 4) * GROUP_BYTES;
}

// ---- the sketch ----
static float size4(const float *x) { return fabsf(x[0]) + fabsf(x[1]) + fabsf(x[2]) + fabsf(x[3]); }

// For each place and each of the 16 sign patterns its part of the dot product,
// one scale for all places, every place shifted to start at 0.
static void tables(MoeList *l, int t, const float *rest)
{
    float max = 0, off = 0;
    int most = K_ENTRY(PLACES);
    for (int j = 0; j < PLACES; j++) {
        float sum = size4(rest + 4 * j);
        max = sum > max ? sum : max;
        off += sum;
    }
    float scale = max > 0 ? (float)most / (2 * max) : 0;
    uint8_t *tab = l->tab + (size_t)t * PLACES * 16;
    for (int j = 0; j < PLACES; j++) {
        const float *x = rest + 4 * j;
        float shift = size4(x);
        for (int v = 0; v < 16; v++) {
            float sum = shift;
            for (int b = 0; b < 4; b++)
                sum += v >> b & 1 ? x[b] : -x[b];
            long q = lrintf(sum * scale);
            tab[16 * j + v] = q < 0 ? 0 : q > most ? most : (uint8_t)q;
        }
    }
    l->inv[t] = scale > 0 ? 1.0f / scale : 0;
    l->off[t] = off;
}

typedef struct { MoeList *l; const float *h; } Pass;

// what the list needs from one state: its part along the basis and the tables
static void state_item(void *arg, int t)
{
    Pass *p = arg;
    MoeList *l = p->l;
    const float *h = p->h + (size_t)t * DIM;
    float rest[DIM], along[SK_DIM];
    query(h, &l->q[t]);
    memcpy(rest, h, sizeof rest);
    for (int d = 0; d < SK_DIM; d++) {
        const float *u = l->basis + (size_t)d * DIM;
        double sum = 0;
        for (int i = 0; i < DIM; i++)
            sum += (double)u[i] * h[i];
        along[d] = (float)sum;
        for (int i = 0; i < DIM; i++)
            rest[i] -= along[d] * u[i];
    }
    k_turn(rest, l->sign, l->sign + DIM, DIM / 512);
    l->up_s[t] = k_quant_vec(along, SK_DIM, l->up + t * SK_DIM);
    tables(l, t, rest);
}

// estimate = the part along the basis + size of the rest times the sign sum
static void words_item(void *arg, int item)
{
    MoeList *l = ((Pass *)arg)->l;
    int groups = l->vocab / K_GROUP, first = item * CHUNK;
    int ng = groups - first < CHUNK ? groups - first : CHUNK;
    uint16_t sum[MOE_LIST_STATES * CHUNK * K_GROUP];
    k_sketch(ng, l->bits + (size_t)first * PLACES * 16, l->nh, l->tab, sum, PLACES);
    int w0 = first * K_GROUP, words = ng * K_GROUP;
    for (int t = 0; t < l->nh; t++) {
        float *y = l->est + (size_t)t * l->vocab + w0;
        const uint16_t *u = sum + (size_t)t * words;
        float inv = l->inv[t], off = l->off[t];
        for (int i = 0; i < words; i++)
            y[i] = l->f[w0 + i] * ((float)u[i] * inv - off);
    }
    // 4 words per call, up to 4 states each
    float out[16];
    for (int g = w0 / 4; g < (w0 + words) / 4; g++) {
        const uint8_t *base = l->p + (size_t)g * 72;
        for (int t0 = 0; t0 < l->nh; t0 += 4) {
            int nin = l->nh - t0 < 4 ? l->nh - t0 : 4;
            k_q4_gemm(1, base, (const float16 *)(base + 64), l->up + t0 * SK_DIM, l->up_s + t0,
                      nin, out, 1024);
            for (int i = 0; i < nin; i++) {
                float *y = l->est + (size_t)(t0 + i) * l->vocab + 4 * g;
                for (int r = 0; r < 4; r++)
                    y[r] += out[4 * i + r];
            }
        }
    }
}

long moe_list_pass(MoeList *l, const float *h, int nh, int cap)
{
    l->nh = nh < 1 ? 1 : nh > MOE_LIST_STATES ? MOE_LIST_STATES : nh;
    Pass p = { l, h };
    par(l->nh, state_item, &p, cap);
    par((l->vocab / K_GROUP + CHUNK - 1) / CHUNK, words_item, &p, cap);
    // signs, main directions, sizes: read once for all states
    return (long)l->vocab / K_GROUP * PLACES * 16 + (long)l->vocab / 4 * 72 + 4L * l->vocab;
}

static int by_number(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

int moe_list_pick(MoeList *l, int t, const uint8_t *allow, int *id, float *score, long *bytes)
{
    if (t < 0 || t >= l->nh)
        return 0;
    const float *y = l->est + (size_t)t * l->vocab;
    if (allow) {                // the estimates stay: another list may follow
        for (int i = 0; i < l->vocab; i++)
            l->only[i] = allow[i] ? y[i] : -INFINITY;
        y = l->only;
    }
    int found = k_best(y, l->vocab, l->k, id), n = 0;
    qsort(id, found, sizeof *id, by_number);    // address order, and ties as with all words
    for (int i = 0; i < found; i++)
        if (!allow || allow[id[i]])
            id[n++] = id[i];
    long groups = scores_of(l, &l->q[t], id, n, score);
    if (bytes)
        *bytes += groups * GROUP_BYTES;
    return n;
}
