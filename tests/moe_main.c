// Command for tests of the model with experts (not part of the app).
//   moe_main convert MODEL.gguf OUT.sme
//   moe_main run OUT.sme WORDS [options]     WORDS: int32 word numbers
//     -from N -n N      which words (default all)     -batch N   words per pass (32)
//     -threads N        (6)                           -loaders N (2)
//     -slots N          experts in RAM (all)          -warm  -save-use
//     -tile KB          piece of a matrix (64)
//     -states FILE      last hidden state of every word
//     -top FILE         20 best words of every word   -layers FILE  every layer
//     -experts FILE     the experts chosen, int16 [word][23][8]
//   moe_main state OUT.sme WORDS -n N ...    mark/rewind and save/load give the same bits
//   moe_main replay OUT.sme TRACE... -slots N   only the expert store (loads per word)
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "kernels.h"
#include "moe.h"
#include "moe_store.h"
#include "pool.h"

#define DIM 1536
#define LAYERS 24
#define TOP 20

static double seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static const char *opt(int argc, char **argv, const char *name, const char *otherwise)
{
    for (int i = 4; i < argc; i++)
        if (!strcmp(argv[i], name))
            return i + 1 < argc ? argv[i + 1] : "";
    return otherwise;
}

static int has(int argc, char **argv, const char *name)
{
    return opt(argc, argv, name, NULL) != NULL;
}

static int *read_words(const char *path, int *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    *n = (int)(ftell(f) / 4);
    fseek(f, 0, SEEK_SET);
    int *w = malloc((size_t)*n * 4);
    if (fread(w, 4, *n, f) != (size_t)*n)
        exit(1);
    fclose(f);
    return w;
}

// the values of every layer, one after another: [layer][attn, out][word][DIM]
typedef struct { float *v; int total, at; } Layers;

static void keep(void *arg, const char *name, int layer, const float *x, int width, int n)
{
    Layers *l = arg;
    int which = !strcmp(name, "out");
    memcpy(l->v + ((size_t)(2 * layer + which) * l->total + l->at) * width, x,
           (size_t)n * width * 4);
}

static void print_stats(Moe *m, int words, double sec)
{
    MoeStats s;
    moe_stats(m, &s);
    printf("%d words, %.2f s (%.1f words/s); experts: %ld loads, %.0f MB, waited %.2f s, "
           "%d of %d in RAM\n", words, sec, words / sec, s.loads, s.bytes / 1e6, s.wait_s,
           s.in_ram, s.slots);
}

// words[0..n) in passes of `batch`, states of all of them into h
static void feed(MoeCtx *c, const int *words, int n, int batch, float *h)
{
    static uint8_t all[MOE_BATCH];
    memset(all, 1, sizeof all);
    for (int i = 0; i < n; i += batch) {
        int k = n - i < batch ? n - i : batch;
        moe_forward(c, words + i, k, h ? all : NULL, h ? h + (size_t)i * DIM : NULL);
    }
}

static int same(const char *what, const float *a, const float *b, int n)
{
    int ok = !memcmp(a, b, (size_t)n * DIM * 4);
    printf("%-28s %s\n", what, ok ? "same bits" : "DIFFERENT");
    return ok;
}

static int state_test(Moe *m, const int *words, int n, int batch)
{
    int k = n / 2, ok = 1;
    float *full = malloc((size_t)n * DIM * 4), *h = malloc((size_t)n * DIM * 4);
    MoeCtx *a = moe_ctx_new(m, n + 64), *b = moe_ctx_new(m, n + 64);
    feed(a, words, n, batch, full);

    feed(b, words, k, batch, h);
    moe_ctx_mark(b);
    char file[] = "/tmp/moe_state.XXXXXX";
    int fd = mkstemp(file);
    if (fd < 0 || moe_ctx_save(b, moe_ctx_len(b), file))
        return 1;
    feed(b, words, n - k, batch, NULL);                 // other words
    ok &= moe_ctx_keeps(b, n) == n;
    ok &= moe_ctx_keeps(b, k + 3) == k && moe_ctx_keeps(b, k - 1) == 0;
    ok &= moe_ctx_rewind(b, k + 3) == k;
    feed(b, words + k, n - k, batch, h + (size_t)k * DIM);
    ok &= same("after mark and rewind", full, h, n);

    MoeCtx *c = moe_ctx_new(m, n + 64);
    if (moe_ctx_load(c, file) || moe_ctx_len(c) != k ||
        memcmp(moe_ctx_words(c), words, (size_t)k * 4))
        ok = 0, printf("load failed\n");
    feed(c, words + k, n - k, batch, h + (size_t)k * DIM);
    ok &= same("after save and load", full, h, n);

    ok &= moe_ctx_rewind(c, 1) == 0 && moe_ctx_len(c) == 0;
    feed(c, words, n, batch, h);
    ok &= same("after rewind to 0", full, h, n);
    printf("chat memory: %ld bytes\n", moe_ctx_bytes(b));
    moe_ctx_drop(a), moe_ctx_drop(b), moe_ctx_drop(c);
    free(a), free(b), free(c), free(full), free(h);
    remove(file);
    printf("state test %s\n", ok ? "passed" : "FAILED");
    return !ok;
}

// TRACE (trace.cpp): n, layers, used, n words, [layer][word][used] int16. Words
// that the model wrote are fed one by one, the others in blocks of 512: which
// ones it wrote comes from TRACE.own (one byte per word), if that file is there.
static void replay(Moe *m, int ntrace, char **trace)
{
    double sum[2] = { 0 }, count[2] = { 0 };
    for (int f = 0; f < ntrace; f++) {
        FILE *in = fopen(trace[f], "rb");
        int head[3];
        if (!in || fread(head, 4, 3, in) != 3)
            exit(1);
        int n = head[0], L = head[1], used = head[2];
        int16_t *t = malloc((size_t)n * L * used * 2), *e = malloc((size_t)512 * L * used * 2);
        fseek(in, 4L * n, SEEK_CUR);
        if (fread(t, 2, (size_t)n * L * used, in) != (size_t)n * L * used)
            exit(1);
        fclose(in);
        uint8_t *own = calloc(n, 1);
        char name[1024];
        snprintf(name, sizeof name, "%s.own", trace[f]);
        int from = 0;
        if ((in = fopen(name, "rb"))) {
            if (fread(&from, 4, 1, in) != 1 || fread(own, 1, n, in) != (size_t)n)
                exit(1);
            fclose(in);
        }
        for (int i = from; i < n; ) {
            int k = 1;
            while (!own[i] && i + k < n && !own[i + k] && k < 512)
                k++;
            for (int l = 0; l < L; l++)
                memcpy(e + (size_t)l * k * used, t + ((size_t)l * n + i) * used, (size_t)k * used * 2);
            moe_replay(m, e, k);
            MoeStats s;
            moe_stats(m, &s);
            if (f) {                            // the first chat warms up
                sum[own[i]] += s.loads;
                count[own[i]] += k;
            }
            i += k;
        }
        free(t), free(e), free(own);
    }
    printf("written: %.0f words, %.3f loads per word; read: %.0f words, %.3f loads per word\n",
           count[1], sum[1] / count[1], count[0], sum[0] / count[0]);
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "convert"))
        return moe_convert(argv[2], argv[3]);
    if (argc < 4) {
        fprintf(stderr, "see the head of moe_main.c\n");
        return 2;
    }
    pool_start(atoi(opt(argc, argv, "-threads", "6")));
    Moe *m = moe_open(argv[2]);
    if (!m)
        return 1;
    moe_loaders(m, atoi(opt(argc, argv, "-loaders", "2")));
    if (has(argc, argv, "-slots"))
        moe_room(m, atol(opt(argc, argv, "-slots", "0")) * STORE_SLOT);
    moe_tile(atoi(opt(argc, argv, "-tile", "0")));
    if (has(argc, argv, "-warm"))
        moe_warm(m);

    if (!strcmp(argv[1], "replay")) {
        int nt = 0;
        while (3 + nt < argc && argv[3 + nt][0] != '-')
            nt++;
        double since = seconds();
        replay(m, nt, argv + 3);
        printf("%.1f s\n", seconds() - since);
        moe_close(m);
        pool_stop();
        return 0;
    }

    int total, *words = read_words(argv[3], &total);
    int from = atoi(opt(argc, argv, "-from", "0"));
    int n = atoi(opt(argc, argv, "-n", "0"));
    if (n <= 0 || from + n > total)
        n = total - from;
    words += from;
    int batch = atoi(opt(argc, argv, "-batch", "32"));
    batch = batch < 1 ? 1 : batch > MOE_BATCH ? MOE_BATCH : batch;

    if (!strcmp(argv[1], "state")) {
        int bad = state_test(m, words, n, batch);
        moe_close(m);
        pool_stop();
        free(words - from);
        return bad;
    }

    const char *fs = opt(argc, argv, "-states", NULL), *ft = opt(argc, argv, "-top", NULL);
    const char *fl = opt(argc, argv, "-layers", NULL), *fe = opt(argc, argv, "-experts", NULL);
    FILE *os = fs ? fopen(fs, "wb") : NULL, *ot = ft ? fopen(ft, "wb") : NULL;
    FILE *oe = fe ? fopen(fe, "wb") : NULL;
    Layers layers = { NULL, n, 0 };
    if (fl) {
        layers.v = malloc((size_t)2 * LAYERS * n * DIM * 4);
        moe_probe(m, keep, &layers);
    }
    MoeCtx *c = moe_ctx_new(m, n + 1);
    static uint8_t all[MOE_BATCH];
    memset(all, 1, sizeof all);
    float *h = malloc((size_t)batch * DIM * 4), *score = malloc((size_t)moe_vocab(m) * 4);
    int16_t *e = malloc((size_t)batch * LAYERS * 8 * 2);
    double since = seconds(), scoring = 0;
    for (int i = 0; i < n; i += batch) {
        int k = n - i < batch ? n - i : batch;
        layers.at = i;
        int want = os || ot;
        moe_forward(c, words + i, k, want ? all : NULL, want ? h : NULL);
        if (os)
            fwrite(h, 4, (size_t)k * DIM, os);
        if (oe) {
            moe_chosen(m, e);
            for (int t = 0; t < k; t++)
                for (int l = 1; l < LAYERS; l++)
                    fwrite(e + ((size_t)l * k + t) * 8, 2, 8, oe);
        }
        for (int t = 0; ot && t < k; t++) {
            double at = seconds();
            int best[TOP];
            moe_scores(m, h + (size_t)t * DIM, score);
            k_best(score, moe_vocab(m), TOP, best);
            for (int a = 1; a < TOP; a++)           // best first
                for (int b = a; b && score[best[b]] > score[best[b - 1]]; b--) {
                    int x = best[b];
                    best[b] = best[b - 1];
                    best[b - 1] = x;
                }
            fwrite(best, 4, TOP, ot);
            scoring += seconds() - at;
        }
    }
    print_stats(m, n, seconds() - since - scoring);
    if (scoring > 0)
        printf("output list: %.1f ms per word\n", scoring / n * 1000);
    if (fl) {
        FILE *f = fopen(fl, "wb");
        fwrite(layers.v, 4, (size_t)2 * LAYERS * n * DIM, f);
        fclose(f);
        free(layers.v);
    }
    if (has(argc, argv, "-save-use"))
        moe_use_save(m);
    if (os)
        fclose(os);
    if (ot)
        fclose(ot);
    if (oe)
        fclose(oe);
    moe_ctx_drop(c);
    free(c), free(h), free(score), free(e), free(words - from);
    moe_close(m);
    pool_stop();
    return 0;
}
