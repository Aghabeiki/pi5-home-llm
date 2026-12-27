// Tests of the model with experts that need no model file: the expert store
// alone, and the engine on a made-up model (small_ling.c).
//   moe_fuzz DIR SEED      writes its files into DIR; SEED fixes the random order
// Whatever the order of calls, the experts in RAM or the batch length: an expert
// has its own bytes, a mark is where it was set, a state has the same bits.
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"
#include "moe.h"
#include "moe_store.h"
#include "pool.h"
#include "small_ling.h"

#define DIM 1536
#define STATE (DIM * 4)         // bytes of one hidden state

#define check(x) do { if (!(x)) { printf("failed, line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static uint64_t seed;
static int R(int n)
{
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    return (int)((seed >> 33) % n);
}

// ---- the store alone ----
#define PER 32
#define N (8 * PER)             // experts of 8 layers

static uint64_t off[3 * N];
static uint8_t q41[3 * N];
static uint32_t sum_of[N];

static uint32_t sum(const uint8_t *p)
{
    const uint32_t *q = (const void *)p;
    uint32_t s = 1;
    for (size_t i = 0; i < STORE_SLOT / 4; i += 61)
        s = s * 31 + q[i];
    return s;
}

// a file of random bytes with N experts at random places
static Store *store_made_up(const char *path)
{
    static const int rows[3] = { 512, 512, 1536 }, cols[3] = { 1536, 1536, 512 };
    size_t size = 6 << 20;
    uint8_t *file = malloc(size), *mem = malloc(STORE_SLOT);
    for (size_t i = 0; i < size; i++)
        file[i] = (uint8_t)R(256);
    FILE *f = fopen(path, "wb");
    check(f && fwrite(file, 1, size, f) == size && !fclose(f));
    for (int e = 0; e < N; e++) {
        uint8_t *p = mem;
        for (int i = 0; i < 3; i++, p += STORE_PART) {
            q41[3 * e + i] = !R(16);
            off[3 * e + i] = 1 + R((int)size - 500000);
            k_repack_q4(p, file + off[3 * e + i], rows[i], cols[i] / 32, q41[3 * e + i] ? 20 : 18);
        }
        sum_of[e] = sum(mem);
    }
    free(file);
    free(mem);
    return store_open(path, N, off, q41, rows, cols);
}

static int rooms_change;        // also between the pieces of a round

// all of e[0..n), a round at a time; each must have its bytes until the round ends
static void use(Store *s, int *e, int n, int most)
{
    for (int at = 0; at < n; ) {
        int k = store_want(s, e + at, n - at, most), ready[N], got, seen = 0;
        check(k > 0 && k <= most);
        while ((got = store_ready(s, ready)) > 0) {
            for (int i = 0; i < got; i++)
                check(sum(store_mem(s, ready[i])) == sum_of[ready[i]]);
            seen += got;
            if (rooms_change && !R(8))
                store_room(s, (long)(STORE_MIN + R(160)) * STORE_SLOT);
        }
        check(seen == k);
        for (int i = at; i < at + k; i++)       // still there, and not changed
            check(store_mem(s, e[i]) && sum(store_mem(s, e[i])) == sum_of[e[i]]);
        store_done(s);
        at += k;
    }
}

static void store_random(Store *s, int rounds)
{
    rooms_change = 1;
    for (int round = 0; round < rounds; round++) {
        int layer = R(N / PER), ids[PER], n = 0;
        for (int e = layer * PER; e < (layer + 1) * PER; e++)
            if (R(3)) {
                ids[n++] = e;
                store_used(s, e, 1 + R(4), round);
            }
        if (!R(4))
            store_room(s, (long)(STORE_MIN + R(160)) * STORE_SLOT);
        if (!R(8))
            store_warm(s);
        if (!R(50))
            store_loaders(s, 1 + R(6));
        store_ahead(s, R(2) ? N : (layer + 1) * PER, PER);
        use(s, ids, n, R(2) ? N : 1 + R(40));
    }
}

// which experts of a layer are in RAM
static int here(const Store *s, int layer)
{
    int n = 0;
    for (int e = layer * PER; e < (layer + 1) * PER; e++)
        n += store_mem(s, e) != NULL;
    return n;
}

static void load_layer(Store *s, int layer, int n, double score)
{
    int ids[PER];
    for (int i = 0; i < n; i++) {
        ids[i] = layer * PER + i;
        store_used(s, ids[i], score, 0);
    }
    use(s, ids, n, N);
}

// the room is 64 experts: what goes for 16 new ones
static void store_order(const char *path)
{
    Store *s = store_made_up(path);
    store_room(s, 64L * STORE_SLOT);
    int ids[PER];
    for (int i = 0; i < PER; i++)
        ids[i] = PER + i;

    // a long pass at layer 1: layer 0 is done, though its scores are high
    load_layer(s, 0, PER, 100);
    load_layer(s, 3, PER, 1);
    for (int i = 0; i < PER; i++)
        store_used(s, ids[i], 10, 0);           // the ones now asked for
    store_ahead(s, 2 * PER, PER);
    use(s, ids, 16, N);
    check(here(s, 0) == 16 && here(s, 1) == 16 && here(s, 3) == 32);
    store_close(s);

    // nothing done left: the last layer goes first, whatever the scores
    s = store_made_up(path);
    store_room(s, 64L * STORE_SLOT);
    load_layer(s, 2, PER, 1);
    load_layer(s, 3, PER, 100);
    for (int i = 0; i < PER; i++)
        store_used(s, ids[i], 10, 0);
    store_ahead(s, 2 * PER, PER);
    use(s, ids, 16, N);
    check(here(s, 2) == 32 && here(s, 3) == 16 && here(s, 1) == 16);
    // a short pass: the score alone
    store_ahead(s, N, PER);
    use(s, ids + 16, 16, N);
    check(here(s, 2) == 16 && here(s, 3) == 16 && here(s, 1) == 32);
    // those in RAM come first, from the whole list
    int mixed[4] = { 0, 1, PER, PER + 1 };
    check(store_want(s, mixed, 4, 2) == 2 && mixed[0] >= PER && mixed[1] >= PER);
    while (store_ready(s, ids) > 0)
        ;
    store_done(s);
    store_close(s);
}

static void store_warm_end(const char *path)
{
    Store *s = store_made_up(path);
    check(!store_warming(s));
    store_warm(s);                          // nothing was ever used: soon over
    while (store_warming(s))
        ;
    for (int e = 0; e < 100; e++)
        store_used(s, e, 1, 0);
    store_room(s, 80L * STORE_SLOT);        // full before all of them are read
    store_warm(s);
    check(store_warming(s));
    while (store_warming(s))
        ;
    long loads, bytes;
    double wait;
    int in_ram, slots;
    store_counts(s, &loads, &bytes, &wait, &in_ram, &slots);
    check(in_ram == 80 && loads == 80);     // and warming is over only when they are read
    store_close(s);
}

// ---- the engine ----
static Moe *m;
static int stop_in = -1;        // stop at this question of the engine, -1: never

static void shake(void)
{
    if (!R(3))
        moe_room(m, (long)(STORE_MIN + R(70)) * STORE_SLOT);
    if (!R(4))
        moe_warm(m);
    if (!R(8))
        moe_caps(m, 1 + R(6), 1 + R(6));
    if (!R(8))
        moe_tile(R(2) ? 0 : 4 << R(8));
}

static int ask(void *arg)
{
    (void)arg;
    if (!R(40))
        shake();
    return stop_in > 0 && --stop_in == 0;
}

typedef struct { const int *words; const float *ref; int n; float *h; uint8_t want[MOE_BATCH]; } Text;

// words [len, len + nb) of the text into a chat that holds its first len words;
// every wanted state must have the bits of the plain run
static int feed(MoeCtx *c, Text *t, int nb)
{
    int len = moe_ctx_len(c);
    for (int i = 0; i < nb; i++)
        t->want[i] = R(2);
    if (moe_forward(c, t->words + len, nb, t->want, t->h)) {
        check(moe_ctx_len(c) == len);
        return 0;
    }
    const float *got = t->h;
    for (int i = 0; i < nb; i++)
        if (t->want[i]) {
            check(!memcmp(got, t->ref + (size_t)(len + i) * DIM, STATE));
            got += DIM;
        }
    return 1;
}

static void feed_to(MoeCtx *c, Text *t, int len)
{
    while (moe_ctx_len(c) < len) {
        int left = len - moe_ctx_len(c);
        check(feed(c, t, left < 32 ? left : 32));
    }
}

static void gone(MoeCtx *c)
{
    moe_ctx_drop(c);
    free(c);
}

// marks are exactly where they were set, through stop, copy, rewind and files
static void marks(Text *t, const char *file)
{
    MoeCtx *a = moe_ctx_new(m, t->n), *b = moe_ctx_new(m, t->n);
    stop_in = -1;
    feed_to(a, t, 10);
    moe_ctx_mark_begin(a, 10);
    for (int len = 15; len <= 25; len += 5) {       // 3 marks, room for 2
        feed_to(a, t, len);
        moe_ctx_mark(a);
    }
    feed_to(a, t, 30);
    check(moe_ctx_begin(a) == 10);
    check(moe_ctx_keeps(a, 30) == 30 && moe_ctx_keeps(a, 29) == 25 && moe_ctx_keeps(a, 24) == 20);
    check(moe_ctx_keeps(a, 19) == 10 && moe_ctx_keeps(a, 9) == 0);

    stop_in = 2;                                    // a long pass, stopped inside
    check(moe_forward(a, t->words + 30, 100, NULL, NULL) == 1);
    stop_in = -1;
    check(moe_ctx_len(a) == 30 && moe_ctx_keeps(a, 29) == 25 && moe_ctx_begin(a) == 10);

    check(moe_ctx_copy(a, b, 20));
    check(moe_ctx_len(b) == 20 && moe_ctx_begin(b) == 20 && moe_ctx_keeps(b, 19) == 0);
    feed_to(b, t, 45);

    check(!moe_ctx_save(a, 25, file) && !moe_ctx_load(b, file));
    check(moe_ctx_len(b) == 25 && moe_ctx_begin(b) == 25);
    feed_to(b, t, 40);

    check(moe_ctx_rewind(a, 29) == 25 && moe_ctx_keeps(a, 24) == 20);
    check(moe_ctx_rewind(a, 22) == 20 && moe_ctx_keeps(a, 25) == 20 && moe_ctx_keeps(a, 19) == 10);
    feed_to(a, t, 40);
    moe_ctx_keep_others(a, 0);
    check(moe_ctx_keeps(a, 39) == 10 && moe_ctx_begin(a) == 10);
    gone(a);
    gone(b);
}

// Random calls on two chats. ok[i]: so many words of chat i are those of the
// text; after them it may hold others.
static void engine_random(Text *t, int calls, const char *file)
{
    static int other[400];
    static float last[DIM];
    for (int i = 0; i < 400; i++)
        other[i] = R(SMALL_WORDS);
    MoeCtx *k[2] = { moe_ctx_new(m, t->n + 100), moe_ctx_new(m, t->n + 100) };
    int ok[2] = { 0, 0 }, saved = -1;
    while (calls--) {
        int a = R(2), op = R(12), len = moe_ctx_len(k[a]);
        MoeCtx *q = k[a];
        int to = moe_ctx_keeps(q, len ? R(len + 1) : 0), begin = moe_ctx_begin(q);
        check(!begin || begin > len || moe_ctx_keeps(q, begin) == begin);    // not lost
        shake();
        if (op <= 5) {                              // the next words of the text
            if (ok[a] < len) {
                len = moe_ctx_rewind(q, ok[a]);
                check(len <= ok[a] && !memcmp(moe_ctx_words(q), t->words, (size_t)len * 4));
                if (len && moe_ctx_last(q, len, last))
                    check(!memcmp(last, t->ref + (size_t)(len - 1) * DIM, STATE));
                ok[a] = len;
            }
            int nb = 1 + (R(3) ? R(20) : R(150));    // some long enough to stop
            nb = len + nb > t->n ? t->n - len : nb;
            if (!nb) {
                moe_ctx_rewind(q, R(t->n));
                ok[a] = moe_ctx_len(q);
                continue;
            }
            stop_in = R(3) ? -1 : 1 + R(60);
            if (feed(q, t, nb))
                ok[a] = len + nb;
            stop_in = -1;
        } else if (op == 6) {
            moe_ctx_mark(q);
        } else if (op == 7) {
            moe_ctx_mark_begin(q, R(2) ? len : to);
            moe_ctx_keep_others(q, R(3));
        } else if (op == 8) {                       // other words
            int nb = 1 + R(100);
            if (len + nb <= t->n + 100)
                moe_forward(q, other + R(300), nb, NULL, NULL);
        } else if (op == 9) {
            if (to && to <= ok[a] && !moe_ctx_save(q, to, file)) {
                saved = to;
            } else if (saved >= 0) {
                check(!moe_ctx_load(k[!a], file) && moe_ctx_len(k[!a]) == saved);
                ok[!a] = saved;
            }
        } else if (op == 10) {
            if (to && moe_ctx_copy(q, k[!a], to)) {
                check(moe_ctx_len(k[!a]) == to && moe_ctx_begin(k[!a]) == to);
                ok[!a] = ok[a] < to ? ok[a] : to;
            }
        } else if (!R(3)) {
            moe_quiet(m);
            moe_wake(m);
        } else if (!R(2)) {
            moe_trim(m);
        } else {
            moe_loaders(m, 1 + R(5));
        }
    }
    gone(k[0]);
    gone(k[1]);
}

// A few words at a time behind more earlier words than one round of the
// attention takes (192 + 16 * 192), against long batches.
static void engine_deep(const int *words, float *ref, float *h)
{
    int n = 3340, from = 3270;              // the second round starts at 3264
    static uint8_t all[MOE_BATCH];
    memset(all, 1, sizeof all);
    moe_room(m, (long)(SMALL_LAYERS * SMALL_EXPERTS) * STORE_SLOT);
    moe_caps(m, 0, 0);
    MoeCtx *x = moe_ctx_new(m, n), *y = moe_ctx_new(m, n);
    for (int i = 0; i < n; ) {
        int end = i < from ? from : n, k = end - i < MOE_BATCH ? end - i : MOE_BATCH;
        moe_forward(x, words + i, k, all, ref + (size_t)i * DIM);
        i += k;
        if (i == from)
            moe_ctx_mark(x);
    }
    check(moe_ctx_copy(x, y, from));
    for (int i = from, t = 0; i < n; t++) {
        int k = 1 + t % 7 < n - i ? 1 + t % 7 : n - i;
        moe_caps(m, 1 + t % 5, 1 + t % 3);
        moe_forward(y, words + i, k, all, h);
        check(!memcmp(h, ref + (size_t)i * DIM, (size_t)k * STATE));
        i += k;
    }
    gone(x);
    gone(y);
}

int main(int argc, char **argv)
{
    check(argc == 3);
    seed = strtoull(argv[2], NULL, 10);
    printf("seed %s\n", argv[2]);
    fflush(stdout);
    char sme[512], gguf[512], other[512];
    snprintf(sme, sizeof sme, "%s/small.sme", argv[1]);
    snprintf(gguf, sizeof gguf, "%s/small.gguf", argv[1]);
    snprintf(other, sizeof other, "%s/other", argv[1]);
    pool_start(5);

    store_order(other);
    store_warm_end(other);
    Store *s = store_made_up(other);
    store_random(s, 600);
    store_close(s);
    printf("store: passed\n");
    fflush(stdout);

    small_ling(sme, gguf);
    m = moe_open(sme);
    check(m);
    enum { WORDS = 600, DEEP = 3340 };
    static int words[DEEP];
    for (int i = 0; i < DEEP; i++)
        words[i] = R(SMALL_WORDS);
    float *ref = malloc((size_t)DEEP * STATE), *h = malloc((size_t)MOE_BATCH * STATE);
    static Text t;
    t.words = words, t.ref = ref, t.n = WORDS, t.h = h;
    static uint8_t all[MOE_BATCH];
    memset(all, 1, sizeof all);
    MoeCtx *plain = moe_ctx_new(m, WORDS);
    moe_forward(plain, words, WORDS, all, ref);
    gone(plain);
    for (size_t i = 0; i < (size_t)WORDS * DIM; i++)
        check(ref[i] > -1e6f && ref[i] < 1e6f);

    moe_stop_when(m, ask, NULL);
    marks(&t, other);
    printf("marks: passed\n");
    fflush(stdout);
    engine_random(&t, 90, other);
    printf("random calls: passed\n");
    fflush(stdout);
    moe_stop_when(m, NULL, NULL);
    engine_deep(words, ref, h);
    printf("deep: passed\n");

    free(ref);
    free(h);
    moe_close(m);
    pool_stop();
    remove(other);
    return 0;
}
