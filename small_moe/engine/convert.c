// GGUF (Q4_0 model + Q4_0 helper) -> gemma.sme
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "convert.h"
#include "moe.h"
#include "kernels.h"
#include "pool.h"

// A short chat in many languages, with code and numbers. It is put into the
// program, so that "sme convert" needs no other file.
__asm__(".pushsection .rodata\n"
        ".global sme_sample\n"
        "sme_sample:\n"
        ".incbin \"sample.txt\"\n"
        ".byte 0\n"
        ".popsection\n");
extern const char sme_sample[];

// ---- reading GGUF ----
static const uint8_t *take(Gguf *g, uint64_t n)
{
    if (n > (uint64_t)(g->end - g->p))
        die("file too short");
    const uint8_t *r = g->p;
    g->p += n;
    return r;
}
static uint32_t u32(Gguf *g) { uint32_t v; memcpy(&v, take(g, 4), 4); return v; }
static uint64_t u64(Gguf *g) { uint64_t v; memcpy(&v, take(g, 8), 8); return v; }

static void gstring(Gguf *g, char *out, size_t max)
{
    uint64_t n = u64(g);
    const uint8_t *s = take(g, n);
    if (out) {
        size_t m = n < max - 1 ? n : max - 1;
        memcpy(out, s, m);
        out[m] = 0;
    }
}

static int type_size(int t)
{
    static const int s[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    return t >= 0 && t < 13 ? s[t] : 0;
}

static void skip_value(Gguf *g, int t)
{
    if (t == 8) {
        gstring(g, NULL, 0);
    } else if (t == 9) {
        int et = (int)u32(g);
        uint64_t n = u64(g);
        if (et == 8 || et == 9)
            while (n--)
                skip_value(g, et);
        else if (!type_size(et))
            die("unknown value type %d", et);
        else if (n > (uint64_t)(g->end - g->p) / type_size(et))     // before n * size
            die("file too short");
        else
            take(g, n * type_size(et));
    } else if (type_size(t)) {
        take(g, type_size(t));
    } else {
        die("unknown value type %d", t);
    }
}

// A cut file is found here, not by a crash while its tensors are read.
static void check_tensor(const Gguf *g, const GTensor *t)
{
    static const struct { int type, values, bytes; } block[] = {
        { G_F32, 1, 4 }, { G_F16, 1, 2 }, { 30 /* BF16 */, 1, 2 }, { G_Q4_0, 32, 18 },
        { 3 /* Q4_1 */, 32, 20 }, { 6 /* Q5_0 */, 32, 22 }, { 8 /* Q8_0 */, 32, 34 },
        { G_Q6_K, 256, 210 } };
    uint64_t n = 1, most = 2 * g->size;         // no type has two values in a byte
    for (int d = 0; d < 3; d++) {
        if (!t->ne[d] || t->ne[d] > most / n)
            die("%s: file too short for its shape", t->name);
        n *= t->ne[d];
    }
    uint64_t bytes = 0;                         // other types are refused when used
    for (size_t i = 0; i < sizeof block / sizeof *block; i++)
        if (block[i].type == t->type)
            bytes = (n + block[i].values - 1) / block[i].values * block[i].bytes;
    if (g->data > g->size || t->off > g->size - g->data || bytes > g->size - g->data - t->off)
        die("%s: file too short", t->name);
}

#define MOST_ENTRIES 65536      // tensors or keys; real files have about a thousand

void gguf_open(Gguf *g, const char *path)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st))
        die("%s: %s", path, strerror(errno));
    g->size = st.st_size;
    g->map = mmap(NULL, g->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (g->map == MAP_FAILED)
        die("mmap %s", path);
    close(fd);
    g->p = g->map;
    g->end = g->map + g->size;
    if (memcmp(take(g, 4), "GGUF", 4) || u32(g) < 2)
        die("%s is not a GGUF file", path);
    uint64_t nt = u64(g), nk = u64(g);
    if (nt > MOST_ENTRIES || nk > MOST_ENTRIES)
        die("%s: damaged, too many entries", path);
    g->nt = (int)nt;
    g->nk = (int)nk;
    g->t = calloc(nt + 1, sizeof *g->t);
    g->k = calloc(nk + 1, sizeof *g->k);
    if (!g->t || !g->k)
        die("no memory");
    for (int i = 0; i < g->nk; i++) {
        gstring(g, g->k[i].key, sizeof g->k[i].key);
        g->k[i].type = (int)u32(g);
        g->k[i].val = g->p;
        skip_value(g, g->k[i].type);
    }
    for (int i = 0; i < g->nt; i++) {
        GTensor *t = &g->t[i];
        gstring(g, t->name, sizeof t->name);
        int nd = (int)u32(g);
        t->ne[0] = t->ne[1] = t->ne[2] = 1;
        for (int d = 0; d < nd; d++)
            t->ne[d < 3 ? d : 2] = u64(g);
        t->type = (int)u32(g);
        t->off = u64(g);
    }
    g->data = ((uint64_t)(g->p - g->map) + 31) & ~31ull;
    for (int i = 0; i < g->nt; i++)
        check_tensor(g, &g->t[i]);
}

static const uint8_t *key_value(const Gguf *g, const char *suffix, int *type)
{
    size_t n = strlen(suffix);
    for (int i = 0; i < g->nk; i++) {
        size_t m = strlen(g->k[i].key);
        const char *dot = strchr(g->k[i].key, '.');
        if (dot && m >= n && !strcmp(dot + 1, suffix)) {
            if (type)
                *type = g->k[i].type;
            return g->k[i].val;
        }
    }
    die("key %s missing", suffix);
}

// what kind of model the GGUF holds
static const char *architecture(const Gguf *g)
{
    static char name[32];
    int type;
    const uint8_t *v = key_value(g, "architecture", &type);
    uint64_t n;
    memcpy(&n, v, 8);
    snprintf(name, sizeof name, "%.*s", type == 8 && n < sizeof name ? (int)n : 0, v + 8);
    return name;
}

double key_num(const Gguf *g, const char *suffix)
{
    int t;
    const uint8_t *v = key_value(g, suffix, &t);
    uint32_t u; int32_t s; float f; uint64_t q;
    switch (t) {
    case 4: memcpy(&u, v, 4); return u;
    case 5: memcpy(&s, v, 4); return s;
    case 6: memcpy(&f, v, 4); return f;
    case 10: memcpy(&q, v, 8); return (double)q;
    }
    die("key %s: type %d", suffix, t);
}

uint64_t key_mask(const Gguf *g, const char *suffix)
{
    const uint8_t *v = key_value(g, suffix, NULL);
    uint32_t et; uint64_t n, mask = 0;
    memcpy(&et, v, 4);
    memcpy(&n, v + 4, 8);
    if (et != 7 || n > 64)
        die("%s: not a short list of yes/no", suffix);
    for (uint64_t i = 0; i < n; i++)
        mask |= (uint64_t)(v[12 + i] != 0) << i;
    return mask;
}

const GTensor *find(const Gguf *g, const char *name, int type)
{
    for (int i = 0; i < g->nt; i++)
        if (!strcmp(g->t[i].name, name)) {
            if (g->t[i].type != type)
                die("%s: type %d, expected %d", name, g->t[i].type, type);
            return &g->t[i];
        }
    die("tensor %s missing", name);
}

const uint8_t *tdata(const Gguf *g, const GTensor *t) { return g->map + g->data + t->off; }

// ---- number formats ----
void q6k_row(const uint8_t *block, float *y, int n)
{
    for (int b = 0; b < n / 256; b++, block += 210) {
        const uint8_t *ql = block, *qh = block + 128;
        const int8_t *sc = (const int8_t *)block + 192;
        float16 h;
        memcpy(&h, block + 208, 2);
        float d = k_f16_to_f32(h);
        for (int m = 0; m < 2; m++, y += 128, ql += 64, qh += 32, sc += 8)
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
    }
}

// ---- writing ----
void put(Out *o, const void *p, size_t n)
{
    if (n && fwrite(p, 1, n, o->f) != n)
        die("write: %s", strerror(errno));
}

uint64_t pad_to(Out *o, uint64_t a)
{
    static const uint8_t zero[SME_ALIGN];
    uint64_t at = (uint64_t)ftello(o->f);
    put(o, zero, (a - at % a) % a);
    return (uint64_t)ftello(o->f);
}

SmeTensor *entry(Out *o, const char *name, int type, uint32_t rows, uint32_t cols)
{
    if (o->n == (int)(sizeof o->tab / sizeof *o->tab))
        die("too many tensors");
    SmeTensor *t = &o->tab[o->n++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->type = type;
    t->rows = rows;
    t->cols = cols;
    t->off = pad_to(o, 64);
    return t;
}

void end_entry(Out *o, SmeTensor *t) { t->size = (uint64_t)ftello(o->f) - t->off; }

void w_f32(Out *o, const Gguf *g, const char *name, const char *as)
{
    const GTensor *s = find(g, name, G_F32);
    SmeTensor *t = entry(o, as, T_F32, 1, (uint32_t)(s->ne[0] * s->ne[1]));
    put(o, tdata(g, s), s->ne[0] * s->ne[1] * 4);
    end_entry(o, t);
}

void w_q4(Out *o, const Gguf *g, const char *name, const char *as)
{
    const GTensor *s = find(g, name, G_Q4_0);
    int cols = (int)s->ne[0], rows = (int)s->ne[1], nblk = cols / 32;
    if (cols % 32 || rows % 4)
        die("%s: shape %d x %d", name, rows, cols);
    SmeTensor *t = entry(o, as, T_Q4, rows, cols);
    const uint8_t *src = tdata(g, s);
    uint8_t *w = malloc((size_t)nblk * 64);
    float16 *sw = malloc((size_t)nblk * 8);
    for (int g4 = 0; g4 < rows / 4; g4++) {
        for (int b = 0; b < nblk; b++)
            for (int r = 0; r < 4; r++) {
                const uint8_t *q = src + 18 * ((size_t)(4 * g4 + r) * nblk + b);
                memcpy(&sw[4 * b + r], q, 2);
                for (int c = 0; c < 16; c++)    // nibble n - 8  ->  two's complement
                    w[64 * b + 16 * (c / 4) + 4 * r + c % 4] = q[2 + c] ^ 0x88;
            }
        put(o, w, (size_t)nblk * 64);
        put(o, sw, (size_t)nblk * 8);
    }
    free(w);
    free(sw);
    end_entry(o, t);
}

// Q6_K or F16 matrix -> int8 rows with one scale per row
static void w_i8(Out *o, const Gguf *g, const char *name, int type, const char *as)
{
    const GTensor *s = find(g, name, type);
    int cols = (int)s->ne[0], rows = (int)s->ne[1];
    SmeTensor *t = entry(o, as, T_I8, rows, cols);
    const uint8_t *src = tdata(g, s);
    float *x = malloc(cols * 4), *scale = malloc((size_t)rows * 4);
    int8_t *q = malloc(cols);
    for (int r = 0; r < rows; r++) {
        if (type == G_Q6_K) {
            q6k_row(src + (size_t)r * (cols / 256) * 210, x, cols);
        } else {
            const uint8_t *row = src + (size_t)r * cols * 2;
            for (int c = 0; c < cols; c++) {
                float16 h;
                memcpy(&h, row + 2 * c, 2);
                x[c] = k_f16_to_f32(h);
            }
        }
        scale[r] = k_quant_vec(x, cols, q);
        put(o, q, cols);
    }
    put(o, scale, (size_t)rows * 4);
    free(x);
    free(q);
    free(scale);
    end_entry(o, t);
}

// ---- the sketch of the output list ----
// One word = one row of the output list (the token table) minus the mean row:
// its part along 32 main directions as 4-bit numbers, and of the rest only the
// signs after a fixed rotation, with one size.
#define SK_DIM 32
#define SK_ROWS 8192            // about so many rows tell the directions of a list
#define SK_ROUNDS 30
enum { SK_BASIS, SK_SIGNS, SK_BITS, SK_P, SK_F };       // its tensors, from sk.first on

static void room(Out *o, const char *name, int type, uint32_t rows, uint32_t cols, uint64_t bytes)
{
    SmeTensor *t = entry(o, name, type, rows, cols);
    if (fseeko(o->f, (off_t)bytes, SEEK_CUR))
        die("seek");
    end_entry(o, t);
}

void w_sketch(Out *o, int width, int n, int sample, row_fn row_of, void *from)
{
    if ((width != 1536 && width != 2560) || n % K_GROUP)
        die("the output list has another shape");
    o->sk.row_of = row_of;
    o->sk.from = from;
    o->sk.first = o->n;
    o->sk.width = width;
    o->sk.words = n;
    o->sk.sample = sample;
    room(o, "sk.basis", T_F32, SK_DIM, width, (uint64_t)SK_DIM * width * 4);
    room(o, "sk.signs", T_F32, 2, width, (uint64_t)2 * width * 4);
    pad_to(o, SME_ALIGN);
    room(o, "sk.bits", T_RAW, n / K_GROUP, width * 4, (uint64_t)n / K_GROUP * width * 4);
    room(o, "sk.p", T_Q4, n, SK_DIM, (uint64_t)n / 4 * 72);
    room(o, "sk.f", T_F32, 1, n, (uint64_t)n * 4);
}

static void fill(Out *o, int which, const void *p)
{
    const SmeTensor *t = &o->tab[o->sk.first + which];
    if (fseeko(o->f, (off_t)t->off, SEEK_SET))
        die("seek");
    put(o, p, t->size);
}

static void random_signs(float *x, int n, uint64_t *seed)
{
    for (int i = 0; i < n; i++) {
        *seed = *seed * 6364136223846793005ull + 1442695040888963407ull;
        x[i] = *seed >> 63 ? 1.0f : -1.0f;
    }
}

static float dot(const float *a, const float *b, int n)         // n: a multiple of 8
{
    float s[8] = { 0 };
    for (int i = 0; i < n; i += 8)
        for (int k = 0; k < 8; k++)
            s[k] += a[i + k] * b[i + k];
    return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
}

static void add(float *y, float by, const float *x, int n)
{
    for (int i = 0; i < n; i++)
        y[i] += by * x[i];
}

// 32 directions: at right angles and of length 1
static void upright(float *u, int width, uint64_t *seed)
{
    for (int d = 0; d < SK_DIM; d++) {
        float *a = u + (size_t)d * width, before = dot(a, a, width);
        for (int again = 0; again < 2; again++)         // twice: the first leaves rounding
            for (int e = 0; e < d; e++)
                add(a, -dot(a, u + (size_t)e * width, width), u + (size_t)e * width, width);
        float size = dot(a, a, width);
        if (!(size > 1e-10f * before)) {                // nothing of its own: any other one
            random_signs(a, width, seed);
            d--;
            continue;
        }
        size = 1 / sqrtf(size);
        for (int i = 0; i < width; i++)
            a[i] *= size;
    }
}

// the 32 main directions of n vectors: every round turns a first guess nearer
static float *directions(const float *x, int n, int width)
{
    size_t all = (size_t)SK_DIM * width;
    float *u = malloc(all * 4), *next = malloc(all * 4);
    uint64_t seed = 3;
    random_signs(u, (int)all, &seed);
    upright(u, width, &seed);
    for (int round = 0; round < SK_ROUNDS; round++) {
        memset(next, 0, all * 4);
        for (int i = 0; i < n; i++)
            for (int d = 0; d < SK_DIM; d++) {
                const float *v = x + (size_t)i * width;
                add(next + (size_t)d * width, dot(v, u + (size_t)d * width, width), v, width);
            }
        float *was = u;
        u = next;
        next = was;
        upright(u, width, &seed);
    }
    free(next);
    return u;
}

// The final states of the model when it reads the sample text. The file is
// complete but for its sketch, which reading does not need.
static float *sample_states(const char *file, int width, int *n)
{
    static const char begin[] = "<bos>";
    size_t len = sizeof begin + strlen(sme_sample);
    char *text = malloc(len);
    snprintf(text, len, "%s%s", begin, sme_sample);
    pool_start(4);
    Model *m = model_open(file);
    if (!m || !model_tok(m))
        die("%s: not a complete model", file);
    *n = tok_encode(model_tok(m), text, 1, NULL, 0);
    if (*n <= 0)
        die("%s: the tokenizer cannot read the sample text", file);
    int *words = malloc((size_t)*n * sizeof *words);
    tok_encode(model_tok(m), text, 1, words, *n);
    fprintf(stderr, "reading a sample text of %d words\n", *n);
    float *h = malloc((size_t)*n * width * 4);
    Ctx *c = ctx_new(m, *n);
    uint8_t want[BATCH];
    memset(want, 1, sizeof want);
    for (int i = 0; i < *n; i += BATCH)
        model_forward(c, words + i, *n - i < BATCH ? *n - i : BATCH, want, h + (size_t)i * width);
    ctx_drop(c);
    pool_stop();
    pool_unpin();
    free(words);
    free(text);
    return h;
}

// some rows of the list, minus the mean row
static float *some_rows(const Out *o, const float *mean, int *n)
{
    int step = o->sk.words / SK_ROWS > 1 ? o->sk.words / SK_ROWS : 1, width = o->sk.width;
    *n = o->sk.words / step;
    float *x = malloc((size_t)*n * width * 4);
    for (int i = 0; i < *n; i++) {
        o->sk.row_of(o->sk.from, i * step, x + (size_t)i * width);
        add(x + (size_t)i * width, -1, mean, width);
    }
    return x;
}

static void sketch(Out *o)
{
    int width = o->sk.width, n = o->sk.words, places = width / 4;
    float *x = malloc((size_t)width * 4), *mean = malloc((size_t)width * 4);
    double *sum = calloc(width, sizeof *sum);
    for (int w = 0; w < n; w++) {
        o->sk.row_of(o->sk.from, w, x);
        for (int i = 0; i < width; i++)
            sum[i] += x[i];
    }
    for (int i = 0; i < width; i++)
        mean[i] = (float)(sum[i] / n);

    int many;
    float *some = o->sk.sample ? sample_states(o->tmp, width, &many) : some_rows(o, mean, &many);
    fprintf(stderr, "sketch of the output list\n");
    float *u = directions(some, many, width), *sign = malloc((size_t)2 * width * 4);
    uint64_t seed = 1;
    random_signs(sign, 2 * width, &seed);

    uint8_t *bits = calloc((size_t)n / K_GROUP, (size_t)places * 16);
    uint8_t *p = calloc((size_t)n / 4, 72);
    float *f = malloc((size_t)n * 4);
    for (int w = 0; w < n; w++) {
        float along[SK_DIM], max = 0;
        o->sk.row_of(o->sk.from, w, x);
        add(x, -1, mean, width);
        for (int d = 0; d < SK_DIM; d++) {
            const float *a = u + (size_t)d * width;
            along[d] = dot(a, x, width);
            add(x, -along[d], a, width);
            if (fabsf(along[d]) > fabsf(max))
                max = along[d];
        }
        k_turn(x, sign, sign + width, width / 512);
        double abs = 0;
        uint8_t *group = bits + (size_t)(w / K_GROUP) * places * 16;
        int in = w % K_GROUP;
        for (int i = 0; i < width; i++) {
            abs += fabsf(x[i]);
            if (x[i] >= 0)
                group[16 * (i / 4) + in % 16] |= 1 << (i % 4 + 4 * (in / 16));
        }
        f[w] = (float)(abs / width);

        // 4 bits like Q4_0: the largest value becomes -8
        float16 step = k_f32_to_f16(max / -8.0f);
        float back = k_f16_to_f32(step);
        back = back != 0 ? 1.0f / back : 0;
        uint8_t *block = p + (size_t)(w / 4) * 72;
        int r = w % 4;
        memcpy(block + 64 + 2 * r, &step, 2);
        for (int c = 0; c < SK_DIM; c++) {
            long v = lrintf(along[c] * back);
            v = v < -8 ? -8 : v > 7 ? 7 : v;
            int cg = c % 16;
            block[16 * (cg / 4) + 4 * r + cg % 4] |= (uint8_t)((v & 15) << (c < 16 ? 0 : 4));
        }
    }
    fill(o, SK_BASIS, u);
    fill(o, SK_SIGNS, sign);
    fill(o, SK_BITS, bits);
    fill(o, SK_P, p);
    fill(o, SK_F, f);
    free(some); free(u); free(sign); free(x); free(mean); free(sum); free(bits); free(p); free(f);
}

typedef struct { const uint8_t *src; int width; } Table;

static void gguf_row(void *from, int w, float *x)
{
    const Table *t = from;
    q6k_row(t->src + (size_t)w * (t->width / 256) * 210, x, t->width);
}

static const char *nm(const char *fmt, int i)
{
    static char buf[4][64];
    static int k;
    k = (k + 1) & 3;
    snprintf(buf[k], sizeof buf[k], fmt, i);
    return buf[k];
}

// the helper model's tensors
void w_helper(Out *o, const Gguf *a, const SmeHead *h, int test)
{
    pad_to(o, SME_ALIGN);
    w_q4(o, a, "nextn.pre_projection.weight", "a.pre");
    w_f32(o, a, "rope_freqs.weight", "a.rope_freqs");
    static const char *const apart[] = {
        "attn_norm", "attn_q", "attn_q_norm", "attn_output", "post_attention_norm", "ffn_norm",
        "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm", "layer_output_scale" };
    for (int l = 0; l < (int)h->a_layer; l++) {
        pad_to(o, SME_ALIGN);
        for (size_t i = 0; i < sizeof apart / sizeof *apart; i++) {
            char as[48];
            snprintf(as, sizeof as, "a.%d.%s", l, apart[i]);
            const char *from = nm("blk.%d.", l);
            char full[96];
            snprintf(full, sizeof full, "%s%s.weight", from, apart[i]);
            if (strstr(apart[i], "norm") || strstr(apart[i], "scale"))
                w_f32(o, a, full, as);
            else
                w_q4(o, a, full, as);
        }
    }
    w_f32(o, a, "output_norm.weight", "a.output_norm");
    w_q4(o, a, "nextn.post_projection.weight", "a.post");
    pad_to(o, SME_ALIGN);
    if (!test)
        w_q4(o, a, "token_embd.weight", "a.output");
}

void w_begin(Out *o, const char *path)
{
    o->path = path;
    snprintf(o->tmp, sizeof o->tmp, "%s.part", path);
    o->f = fopen(o->tmp, "wb");
    if (!o->f)
        die("%s: %s", o->tmp, strerror(errno));
}

void w_finish(Out *o, const void *head, size_t bytes)
{
    put(o, o->tab, o->n * sizeof *o->tab);
    if (fseeko(o->f, 0, SEEK_SET))
        die("seek");
    put(o, head, bytes);
    if (o->sk.row_of) {
        if (fflush(o->f))
            die("%s: %s", o->tmp, strerror(errno));
        sketch(o);
    }
    if (fflush(o->f) || fsync(fileno(o->f)) || fclose(o->f) || rename(o->tmp, o->path))
        die("%s: %s", o->path, strerror(errno));
}

// tokenizer data, and the end of the file
void w_end(Out *o, SmeHead *h, const char *tok_from, int test)
{
    h->tok_off = pad_to(o, SME_ALIGN);
    if (!test) {
        if (tok_pack(tok_from, o->f))
            die("tokenizer data");
        h->tok_size = (uint64_t)ftello(o->f) - h->tok_off;
    }
    h->table_off = pad_to(o, 64);
    h->n_tensor = o->n;
    w_finish(o, h, sizeof *h);
}

// SME_LAYERS=n (tests of the converter only): write only n layers, no output list
int sme_convert(const char *source, const char *helper, const char *out)
{
    // a GGUF starts with "GGUF"; anything else is taken as safetensors
    char start[4] = { 0 };
    FILE *f = fopen(source, "rb");
    if (!f || fread(start, 1, 4, f) != 4)
        die("%s: %s", source, strerror(errno));
    fclose(f);
    if (memcmp(start, "GGUF", 4))
        return sme_convert_phone(source, helper, out);

    const char *gguf = source;
    Gguf g, a;
    gguf_open(&g, gguf);
    if (!strcmp(architecture(&g), "bailingmoe3")) {     // the model with experts: no helper
        munmap((void *)g.map, g.size);
        free(g.t);
        free(g.k);
        return moe_convert(gguf, out);
    }
    gguf_open(&a, helper);

    static Out o;
    w_begin(&o, out);

    SmeHead h = { .magic = SME_MAGIC };
    h.n_layer = (uint32_t)key_num(&g, "block_count");
    h.width = (uint32_t)key_num(&g, "embedding_length");
    h.n_ple = (uint32_t)key_num(&g, "embedding_length_per_layer_input");
    h.n_head = (uint32_t)key_num(&g, "attention.head_count");
    h.n_own = h.n_layer - (uint32_t)key_num(&g, "attention.shared_kv_layers");
    h.window = (uint32_t)key_num(&g, "attention.sliding_window");
    h.d_full = (uint32_t)key_num(&g, "attention.key_length");
    h.d_sliding = (uint32_t)key_num(&g, "attention.key_length_swa");
    h.eps = (float)key_num(&g, "attention.layer_norm_rms_epsilon");
    h.base_full = (float)key_num(&g, "rope.freq_base");
    h.base_sliding = (float)key_num(&g, "rope.freq_base_swa");
    h.softcap = (float)key_num(&g, "final_logit_softcapping");
    uint64_t mask = key_mask(&g, "attention.sliding_window_pattern");
    h.sliding_mask_lo = (uint32_t)mask;
    h.sliding_mask_hi = (uint32_t)(mask >> 32);
    h.a_layer = (uint32_t)key_num(&a, "block_count");
    h.a_width = (uint32_t)key_num(&a, "embedding_length");
    h.a_head = (uint32_t)key_num(&a, "attention.head_count");
    h.a_sliding_mask = (uint32_t)key_mask(&a, "attention.sliding_window_pattern");
    h.n_kv = (uint32_t)key_num(&g, "attention.head_count_kv");
    if (h.n_kv < 1 || h.n_kv > 2 || h.n_layer > 64)
        die("this model shape is not supported");
    if (key_num(&a, "attention.head_count_kv") != h.n_kv || key_num(&a, "embedding_length_out") != h.width)
        die("%s is the helper of another model", helper);

    const GTensor *emb = find(&g, "token_embd.weight", G_Q6_K);
    const GTensor *ple = find(&g, "per_layer_token_embd.weight", G_Q6_K);
    h.n_vocab = (uint32_t)emb->ne[1];
    h.emb_off = g.data + emb->off;
    h.ple_off = g.data + ple->off;
    h.gguf_size = g.size;
    char real[PATH_MAX];
    if (!realpath(gguf, real) || strlen(real) >= sizeof h.gguf)
        die("path of %s", gguf);
    strcpy(h.gguf, real);

    put(&o, &h, sizeof h);
    const char *env = getenv("SME_LAYERS");
    int test = env != NULL;
    int nl = test ? atoi(env) : (int)h.n_layer;

    w_f32(&o, &g, "rope_freqs.weight", "rope_freqs");
    w_f32(&o, &g, "per_layer_proj_norm.weight", "ple_norm");
    pad_to(&o, SME_ALIGN);
    w_i8(&o, &g, "per_layer_model_proj.weight", G_F16, "ple_proj");

    static const char *const part[] = {     // in the order of use
        "attn_norm", "attn_q", "attn_q_norm", "attn_k", "attn_k_norm", "attn_v", "attn_output",
        "post_attention_norm", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm",
        "inp_gate", "proj", "post_norm", "layer_output_scale" };
    for (int l = 0; l < nl; l++) {
        pad_to(&o, SME_ALIGN);
        for (size_t i = 0; i < sizeof part / sizeof *part; i++) {
            int kv = !strcmp(part[i], "attn_k") || !strcmp(part[i], "attn_k_norm") ||
                     !strcmp(part[i], "attn_v");
            if (kv && l >= (int)h.n_own)
                continue;
            char from[64], as[48];
            snprintf(from, sizeof from, "blk.%d.%s.weight", l, part[i]);
            snprintf(as, sizeof as, "%d.%s", l, part[i]);
            if (strstr(part[i], "norm") || strstr(part[i], "scale"))
                w_f32(&o, &g, from, as);
            else
                w_q4(&o, &g, from, as);
        }
        fprintf(stderr, "layer %d\n", l);
    }
    w_f32(&o, &g, "output_norm.weight", "output_norm");
    if (!test) {
        pad_to(&o, SME_ALIGN);
        fprintf(stderr, "output list\n");
        w_i8(&o, &g, "token_embd.weight", G_Q6_K, "output");
        pad_to(&o, SME_ALIGN);
        const GTensor *list = find(&g, "token_embd.weight", G_Q6_K);
        static Table t;
        t = (Table){ tdata(&g, list), (int)list->ne[0] };
        w_sketch(&o, t.width, (int)list->ne[1], 1, gguf_row, &t);
    }

    w_helper(&o, &a, &h, test);
    w_end(&o, &h, gguf, test);
    return 0;
}
