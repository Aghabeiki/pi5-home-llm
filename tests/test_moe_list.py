#!/usr/bin/env python3
"""Tests of moe_list.c, the short output list of the model with experts.

Always: a made-up list of 4096 words (converter, open, pass, pick, exact scores,
allowed words, old files without the sketch).
With SME_MOE=<prepared file with sketch>: against moe.c's full list on random
states, or on the states in SME_STATES=<file of float32 [n][1536]>; then also
the accuracy of the sketch and the time per word (SME_TIMES=1).
SME_SANITIZE=1 builds with the address and undefined-behaviour checks.
"""
import os
import subprocess
import tempfile
import unittest

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "small_moe", "engine")
SOURCES = ["moe_list.c", "moe.c", "moe_store.c", "convert_moe.c", "convert.c", "convert_phone.c",
           "tokenizer.c", "pool.c", "model.c", "kernels_ref.c"]

HARNESS = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "convert.h"
#include "kernels.h"
#include "moe.h"
#include "moe_list.h"
#include "pool.h"

#define DIM 1536
#define NBLK (DIM / 32)
#define GROUP (NBLK * 136)

#define check(x) do { if (!(x)) { fprintf(stderr, "failed, line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static uint32_t seed = 1;
static float rnd(void)                  // -1 .. 1
{
    seed = seed * 1664525u + 1013904223u;
    return (float)(seed >> 8) / (1 << 23) - 1.0f;
}

static float main_dir[32][DIM];         // what the converter has to find

// a row or a state: partly along the main directions, the rest noise
static void made_up(float *x, float along, float noise)
{
    for (int i = 0; i < DIM; i++)
        x[i] = noise * rnd();
    for (int d = 0; d < 32; d++) {
        float a = along * rnd();
        for (int i = 0; i < DIM; i++)
            x[i] += a * main_dir[d][i];
    }
}

static void row_of(void *from, int w, float *x)
{
    const uint8_t *g = (const uint8_t *)from + (size_t)(w / 4) * GROUP;
    const float16 *sw = (const float16 *)(g + NBLK * 128);
    for (int b = 0; b < NBLK; b++)
        for (int c = 0; c < 32; c++)
            x[DIM / NBLK * b + c] = k_f16_to_f32(sw[4 * b + w % 4]) *
                                    (int8_t)g[128 * b + 16 * (c / 4) + 4 * (w % 4) + c % 4];
}

typedef struct { uint8_t *map; size_t size; const SmeTensor *tab; int n; } File;

static File slurp(const char *path, uint64_t table_off, int n)
{
    File f = { 0 };
    FILE *in = fopen(path, "rb");
    check(in && !fseek(in, 0, SEEK_END));
    f.size = ftell(in);
    check(!posix_memalign((void **)&f.map, 16384, f.size) && !fseek(in, 0, SEEK_SET));
    check(fread(f.map, 1, f.size, in) == f.size);
    fclose(in);
    f.tab = (const SmeTensor *)(f.map + table_off);
    f.n = n;
    return f;
}

// the whole list as moe_scores computes it: the reference for the made-up list
static void full_list(const uint8_t *rows, int v, const float *h, float *out)
{
    int8_t a[DIM];
    float sa[NBLK];
    k_quant_rows(h, 1, DIM, a, sa);
    for (int g = 0; g < v / 4; g++) {
        const uint8_t *w = rows + (size_t)g * GROUP;
        k_q8_gemm(NBLK, w, (const float16 *)(w + NBLK * 128), a, sa, 1, out + 4 * g, 1024);
    }
}

// ---- checks that hold for any list and state ----
static int by_score(const void *a, const void *b)
{
    const float *x = a, *y = b;
    return x[0] < y[0] ? 1 : x[0] > y[0] ? -1 : x[1] < y[1] ? -1 : 1;
}

static void sound(MoeList *l, const float *h, int nh, const float *full)
{
    int v = moe_list_vocab(l), k = moe_list_k(l);
    int *id = malloc(v * 4), *id2 = malloc(v * 4), *first = malloc(v * 4);
    float *s = malloc(v * 4), *s2 = malloc(v * 4), *first_s = malloc(v * 4);
    long bytes = 0;
    moe_list_pass(l, h, 1, 1);
    int n = moe_list_pick(l, 0, NULL, first, first_s, &bytes);
    check(n == k && bytes > 0 && bytes <= (long)n * GROUP);
    for (int i = 0; i < n; i++) {
        check(!i || first[i] > first[i - 1]);       // number order
        check(!memcmp(&first_s[i], &full[first[i]], 4));
    }
    // several states and threads: the same words as alone
    moe_list_pass(l, h, nh, 4);
    for (int t = nh - 1; t >= 0; t--) {
        int m = moe_list_pick(l, t, NULL, id, s, NULL);
        moe_list_pass(l, h + (size_t)t * DIM, 1, 1);
        check(moe_list_pick(l, 0, NULL, id2, s2, NULL) == m);
        check(!memcmp(id, id2, m * 4) && !memcmp(s, s2, m * 4));
        moe_list_pass(l, h, nh, 4);
    }
    // allowed words only; the estimates stay for a pick without them
    uint8_t *allow = calloc(v, 1);
    int want = 0;
    for (int i = 3; i < v; i += 1000, want++)
        allow[i] = 1;
    n = moe_list_pick(l, 0, allow, id, s, NULL);
    check(n == (want < k ? want : k));
    for (int i = 0; i < n; i++)
        check(allow[id[i]] && !memcmp(&s[i], &full[id[i]], 4));
    memset(allow, 0, v);
    check(moe_list_pick(l, 0, allow, id, s, NULL) == 0);
    check(moe_list_pick(l, 0, NULL, id, s, NULL) == k && !memcmp(id, first, k * 4));
    check(moe_list_pick(l, nh, NULL, id, s, NULL) == 0);    // no such state
    free(id); free(id2); free(first); free(s); free(s2); free(first_s); free(allow);
}

// ---- the made-up list ----
static void synth(const char *path)
{
    int v = 4096;
    static Out o;
    uint8_t *rows = calloc(v / 4, GROUP);
    float x[DIM];
    for (int d = 0; d < 32; d++)
        for (int i = 0; i < DIM; i++)
            main_dir[d][i] = rnd() / sqrtf(DIM / 3.0f);
    for (int w = 0; w < v; w++) {
        uint8_t *g = rows + (size_t)(w / 4) * GROUP;
        float16 *sw = (float16 *)(g + NBLK * 128);
        made_up(x, 3.0f, 0.05f);
        for (int b = 0; b < NBLK; b++) {
            int8_t q[32];
            sw[4 * b + w % 4] = k_f32_to_f16(k_quant_vec(x + 32 * b, 32, q));
            for (int c = 0; c < 32; c++)
                g[128 * b + 16 * (c / 4) + 4 * (w % 4) + c % 4] = (uint8_t)q[c];
        }
    }
    w_begin(&o, path);
    char head[64] = "test";
    put(&o, head, sizeof head);
    SmeTensor *t = entry(&o, "output", T_Q8, v, DIM);
    put(&o, rows, (size_t)v / 4 * GROUP);
    end_entry(&o, t);
    w_sketch(&o, DIM, v, 0, row_of, rows);
    uint64_t at = pad_to(&o, 64);
    w_finish(&o, head, sizeof head);

    File f = slurp(path, at, o.n);
    // the converter found the directions the rows were made from
    const float *u = (const float *)(f.map + o.tab[o.sk.first].off);
    for (int d = 0; d < 32; d++) {
        double all = 0, in = 0;
        for (int i = 0; i < DIM; i++)
            all += (double)main_dir[d][i] * main_dir[d][i];
        for (int e = 0; e < 32; e++) {
            double part = 0;
            for (int i = 0; i < DIM; i++)
                part += (double)main_dir[d][i] * u[e * DIM + i];
            in += part * part;
        }
        check(in > 0.99 * all && in < 1.001 * all);
    }
    check(!moe_list_open(f.tab, 1, f.map, f.size));             // a file without sketch
    check(!moe_list_open(f.tab, f.n, f.map, f.size / 2));       // cut off
    MoeList *l = moe_list_open(f.tab, f.n, f.map, f.size);
    check(l && moe_list_vocab(l) == v && moe_list_k(l) == MOE_LIST_BEST);
    int found = 0, id[4096];
    float h[MOE_LIST_STATES * DIM], full[4096], s[4096];
    for (int round = 0; round < 40; round++) {
        for (int t = 0; t < MOE_LIST_STATES; t++)
            made_up(h + (size_t)t * DIM, 8.0f, 0.3f);
        full_list(rows, v, h, full);
        for (int w = 0; w < v; w += 511) {      // against plain sums over the rows
            row_of(rows, w, x);
            double dot = 0, size = 0;
            for (int i = 0; i < DIM; i++) {
                dot += (double)x[i] * h[i];
                size += fabs((double)x[i] * h[i]);
            }
            check(fabs(dot - full[w]) <= 0.02 * size + 1e-3);
        }
        moe_list_best(l, round % 2 ? MOE_LIST_BEST : 7);
        sound(l, h, 1 + round % MOE_LIST_STATES, full);
        moe_list_best(l, 1000000);              // every word: the full list
        check(moe_list_k(l) == v);
        moe_list_pass(l, h, 1, 1);
        check(moe_list_pick(l, 0, NULL, id, s, NULL) == v && !memcmp(s, full, v * 4));
        moe_list_best(l, MOE_LIST_BEST);
        int best = 0;
        for (int i = 1; i < v; i++)
            if (full[i] > full[best])
                best = i;
        int n = moe_list_pick(l, 0, NULL, id, s, NULL);
        for (int i = 0; i < n; i++)
            found += id[i] == best;
    }
    check(found >= 38);
    printf("made-up list: all checks passed, best word found %d of 40\n", found);
    moe_list_close(l);
    moe_list_close(NULL);
    free(rows);
    free(f.map);
}

// ---- a real prepared file ----
typedef struct { float s[20]; int id[20]; int n; double p[20]; int np; } Top;

static void top_of(const float *score, const int *id, int n, Top *t)
{
    float (*c)[2] = malloc((size_t)n * 8);
    int *at = malloc(20 * 4), m = k_best(score, n, 20, at);
    for (int i = 0; i < m; i++) {
        c[i][0] = score[at[i]];
        c[i][1] = (float)(id ? id[at[i]] : at[i]);
    }
    qsort(c, m, 8, by_score);
    double sum = 0, run = 0;
    t->n = m;
    for (int i = 0; i < m; i++) {
        t->s[i] = c[i][0];
        t->id[i] = (int)c[i][1];
        sum += t->p[i] = exp((double)c[i][0] - c[0][0]);
    }
    // top_k 20, then top_p 0.95, temperature 1; renormalised
    for (t->np = 0; t->np < m && run < 0.95 * sum; t->np++)
        run += t->p[t->np];
    for (int i = 0; i < t->np; i++)
        t->p[i] /= run;
    free(c);
    free(at);
}

static void real(const char *path, const char *states, int most)
{
    Moe *m = moe_open(path);
    check(m);
    const MoeHead *head = moe_head(m);
    File f = slurp(path, head->table_off, head->n_tensor);
    MoeList *l = moe_list_open(f.tab, f.n, f.map, f.size);
    check(l && moe_list_vocab(l) == moe_vocab(m));
    int v = moe_vocab(m), n = 0;
    float *h = malloc((size_t)most * DIM * 4);
    if (strcmp(states, "-")) {
        FILE *in = fopen(states, "rb");
        check(in);
        n = fread(h, DIM * 4, most, in);
        fclose(in);
    } else {
        for (n = 0; n < most && n < 10; n++)
            made_up(h + (size_t)n * DIM, 20.0f, 1.0f);
    }
    check(n >= 5);
    float *full = malloc(v * 4), *s = malloc(v * 4);
    int *id = malloc(v * 4);
    for (int i = 0; i < 5; i++) {
        moe_scores(m, h + (size_t)i * DIM, full);
        sound(l, h + (size_t)i * DIM, 1, full);
    }
    moe_scores(m, h, full);
    sound(l, h, 5, full);
    moe_score_words(m, h, (const int[]){ 0, 1, 5, v - 1 }, 4, s);
    check(!memcmp(&s[2], &full[5], 4) && !memcmp(&s[3], &full[v - 1], 4));
    printf("real list: %d words, checks passed\n", v);

    enum { NK = 5 };
    const int ks[NK] = { 64, 128, 256, 512, 1024 };
    int best_in[NK] = { 0 }, all_in[NK] = { 0 }, same20[NK] = { 0 };
    double lost[NK] = { 0 }, read[NK] = { 0 };
    for (int i = 0; i < n; i++) {
        const float *one = h + (size_t)i * DIM;
        Top want, got;
        moe_scores(m, one, full);
        top_of(full, NULL, v, &want);
        moe_list_pass(l, one, 1, 4);
        for (int j = 0; j < NK; j++) {
            long bytes = 0;
            moe_list_best(l, ks[j]);
            int c = moe_list_pick(l, 0, NULL, id, s, &bytes);
            read[j] += bytes;
            for (int x = 0; x < c; x++)
                check(!memcmp(&s[x], &full[id[x]], 4));
            top_of(s, id, c, &got);
            same20[j] += got.n == want.n && !memcmp(got.s, want.s, sizeof got.s[0] * got.n) &&
                         !memcmp(got.id, want.id, sizeof got.id[0] * got.n);
            int missed = 0;
            for (int w = 0; w < want.np; w++) {
                int in = 0;
                for (int x = 0; x < c && !in; x++)
                    in = id[x] == want.id[w];
                if (!in) {
                    lost[j] += want.p[w];
                    missed++;
                }
                if (!w)
                    best_in[j] += in;
            }
            all_in[j] += !missed;
        }
    }
    printf("%d states     k  best word in  all allowed in  chance lost per word  same top 20  exact bytes\n", n);
    for (int j = 0; j < NK; j++)
        printf("%18d  %7d/%d  %9d/%d  %20.2e  %11d  %11.0f\n", ks[j], best_in[j], n, all_in[j], n,
               lost[j] / n, same20[j], read[j] / n);

    // lengths of the rows of the list
    float x[DIM];
    double low = 1e30, high = 0, sum = 0;
    const uint8_t *rows = NULL;
    for (int i = 0; i < f.n; i++)
        if (!strcmp(f.tab[i].name, "output"))
            rows = f.map + f.tab[i].off;
    for (int w = 0; w < v; w++) {
        row_of((void *)rows, w, x);
        double a = 0;
        for (int i = 0; i < DIM; i++)
            a += (double)x[i] * x[i];
        a = sqrt(a);
        low = a < low ? a : low;
        high = a > high ? a : high;
        sum += a;
    }
    printf("row lengths: least %.3f, mean %.3f, most %.3f\n", low, sum / v, high);

    moe_list_best(l, MOE_LIST_BEST);
    for (int threads = 1; getenv("SME_TIMES") && threads <= 4; threads += 3) {
        pool_start(threads);
        moe_caps(m, threads, threads);
        int words = n < 200 ? n : 200;
        double whole = 0, pass = 0, pick = 0, five = 0;
        long bp = 0, bf = 0, be = 0;
        for (int round = 0; round < 2; round++) {       // the first one warms up
            whole = pass = pick = five = 0;
            be = 0;
            for (int i = 0; i < words; i++) {
                const float *one = h + (size_t)i * DIM;
                double a = now();
                moe_scores(m, one, full);
                bf = (long)v / 4 * GROUP;
                double b = now();
                bp = moe_list_pass(l, one, 1, threads);
                double c = now();
                moe_list_pick(l, 0, NULL, id, s, &be);
                double d = now();
                whole += b - a;
                pass += c - b;
                pick += d - c;
            }
            for (int i = 0; i + 5 <= words; i += 5) {
                double a = now();
                moe_list_pass(l, h + (size_t)i * DIM, 5, threads);
                for (int t = 0; t < 5; t++)
                    moe_list_pick(l, t, NULL, id, s, NULL);
                five += now() - a;
            }
        }
        printf("%d thread(s), ms a word: full %.2f, sketch %.2f (pass %.2f, pick %.2f), 5 states "
               "together %.2f a word; MB a word: full %.1f, sketch %.1f + %.2f exact\n",
               threads, 1e3 * whole / words, 1e3 * (pass + pick) / words, 1e3 * pass / words,
               1e3 * pick / words, 1e3 * five / (words / 5 * 5), bf / 1e6, bp / 1e6,
               (double)be / words / 1e6);
        pool_stop();
    }
    moe_list_close(l);
    moe_close(m);
    free(h); free(full); free(s); free(id); free(f.map);
}

int main(int argc, char **argv)
{
    pool_start(4);
    if (!strcmp(argv[1], "synth"))
        synth(argv[2]);
    else if (!strcmp(argv[1], "convert"))
        check(!moe_convert(argv[2], argv[3]));
    else
        real(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 100000);
    pool_stop();
    return 0;
}
"""


def build(folder):
    """The harness with the engine's sources, C kernels."""
    source, program = os.path.join(folder, "harness.c"), os.path.join(folder, "harness")
    with open(source, "w") as f:
        f.write(HARNESS)
    flags = ["-std=c11", "-O3", "-march=native", "-Wall", "-Wextra", "-D_GNU_SOURCE=", "-I", ENGINE]
    if os.environ.get("SME_SANITIZE"):
        flags += ["-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    # from the engine folder: sample.txt is read from there
    subprocess.run([os.environ.get("CC", "gcc"), *flags, "-o", program, source, *SOURCES,
                    "-lm", "-pthread"], cwd=ENGINE, check=True)
    return program


class TestMoeList(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.program = build(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def run_harness(self, *args):
        p = subprocess.run([self.program, *args], capture_output=True, text=True)
        print(p.stdout, end="")
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])

    def test_made_up_list(self):
        self.run_harness("synth", os.path.join(self.folder.name, "list.bin"))

    @unittest.skipUnless(os.environ.get("SME_MOE"), "needs SME_MOE=<prepared file>")
    def test_real_list(self):
        self.run_harness("real", os.environ["SME_MOE"], os.environ.get("SME_STATES", "-"),
                         os.environ.get("SME_MOST", "100000"))


if __name__ == "__main__":
    unittest.main()
