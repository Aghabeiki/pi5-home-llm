// Calls every kernel with each of its buffers right against a page that must not
// be touched: first all buffers end at such a page, then all begin after one.
// A read or write outside a buffer stops the program and names the kernel.
// Only the edges are checked here; results are compared in test_kernels.py.
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "kernels.h"

#define BUFFERS 8                       // of one call
#define ROOM (1 << 18)                  // bytes of one; a multiple of any page size

static uint8_t *room[BUFFERS];
static int used, at_start;
static char now[100];                   // what to say if the call faults

static void fault(int sig)
{
    (void)sig;
    if (write(2, now, strlen(now)) < 0)
        _exit(2);
    _exit(1);
}

// n bytes of a repeating pattern against the page before or after them
static void *bytes(long n)
{
    if (used >= BUFFERS || n > ROOM)
        abort();
    uint8_t *p = room[used++] + (at_start ? 0 : ROOM - n);
    for (long i = 0; i < n; i++)
        p[i] = (uint8_t)(i * 151 + 7);
    return p;
}

// n finite floats of both signs, with zeros among them
static float *floats(long n)
{
    float *x = bytes(4 * n);
    for (long i = 0; i < n; i++)
        x[i] = (float)(i * 37 % 101 - 50) / 16;
    return x;
}

static float16 *halves(long n)
{
    float16 *x = bytes(2 * n);
    for (long i = 0; i < n; i++)
        x[i] = k_f32_to_f16((float)(i % 7 - 3) / 8);
    return x;
}

// the next kernel call, with the sizes that matter for it
static void next(const char *kernel, int a, int b)
{
    used = 0;
    snprintf(now, sizeof now, "%s touched memory outside a buffer (sizes %d, %d; at the %s)\n",
             kernel, a, b, at_start ? "start" : "end");
}

// kernels that take any length
static void any_length(int n)
{
    next("k_quant_vec", n, 0);
    k_quant_vec(floats(n), n, bytes(n));
    next("k_rms", n, 0);
    k_rms(floats(n), n);
    next("k_scale_mul", n, 0);
    k_scale_mul(floats(n), floats(n), floats(n), 0.5f, n);
    next("k_gelu_mul", n, 0);
    k_gelu_mul(floats(n), floats(n), floats(n), n);
    next("k_top_of", n, 0);
    k_top_of(floats(n), n);
    next("k_add", n, 0);
    k_add(floats(n), floats(n), n);
    if (n) {
        next("k_softmax", n, 0);
        k_softmax(floats(n), n);
    }
    for (int k = 0; k <= 9; k += 3) {
        next("k_best", n, k);
        k_best(floats(n), n, k, bytes(4 * (k < n ? k : n)));
    }
    next("k_fixed_out", n, 0);
    k_fixed_out(bytes(4 * n), 5, floats(n), 0.25f, floats(n), n);
    next("k_fixed_round", n, 0);
    k_fixed_round(floats(n), n, 0.25f);
    next("k_exp_mul", n, 0);
    k_exp_mul(floats(n), floats(n), 0.5f, n);
    next("k_silu_mul", n, 0);
    k_silu_mul(floats(n), floats(n), floats(n), n);
    next("k_sigmoid", n, 0);
    k_sigmoid(floats(n), floats(n), n);
    next("k_fix_add", n, 0);
    k_fix_add(bytes(8L * n), floats(n), 0.5f, n);
    next("k_fix_out", n, 0);
    k_fix_out(floats(n), bytes(8L * n), floats(n), n);
}

// kernels whose lengths come in steps; i = 0, 1, 2, ...
// The width of a vector (d) starts at one step: the engine never has none.
static void steps(int i)
{
    int d = 16 * (i + 1), n = 4 * i;

    next("k_rope", 8 * i, 0);
    k_rope(floats(8 * i), floats(4 * i), floats(4 * i), 8 * i);
    next("k_rope_pairs", 2 * i, 0);
    k_rope_pairs(floats(2 * i), floats(i), floats(i), 2 * i);
    next("k_l2_norm", 8 * i, 0);
    k_l2_norm(floats(8 * i), floats(8 * i), 1e-6f, 8 * i);
    next("k_conv_silu", n, 0);
    k_conv_silu(floats(n), floats(n), floats(n), floats(n), floats(n), floats(4 * n), n);
    next("k_mix_round", n, 0);
    k_mix_round(floats(n), 1, n, bytes(n ? 4 * n - 12 : 0));

    for (int rows = 0; rows <= 9; rows++) {
        next("k_q8_rows", rows, d);
        k_q8_rows(rows, d, bytes(rows * d), floats(rows), bytes(d), 0.5f, floats(rows));
        int cols = 8 * (i + 1);
        next("k_f32_rows", rows, cols);
        k_f32_rows(rows, cols, floats(rows * cols), floats(cols), floats(rows));
        next("k_n2_rows", rows, 4 * d);
        long stride = d + 3;            // a row of 4 * d columns is d bytes
        k_n2_rows(rows, stride, bytes(rows ? (rows - 1) * stride + d : 0), bytes(4 * d), 4 * d,
                  bytes(4 * rows));
    }
    for (int m = 0; m <= 9; m++) {      // vectors or keys of d values, with a gap between
        long stride = d + 8, v = m ? (m - 1) * stride + d : 0;
        for (int q = 0; q <= 5; q++) {
            next("k_attn_scores", q, m);
            k_attn_scores(bytes(q * d), q, bytes(v), stride, m, d, bytes(4 * q * m));
        }
        for (int nh = 1; nh <= 4; nh++) {
            long ystride = d + 4;
            next("k_add_heads", nh, m);
            k_add_heads(floats((nh - 1) * ystride + d), ystride, nh, bytes(v), stride,
                        floats(4 * m), m, d);
            if (m % 4)
                continue;
            next("k_mix_heads", nh, m);
            k_mix_heads(floats((nh - 1) * ystride + d), ystride, nh, bytes(v), stride,
                        bytes(4 * m), floats(nh), m, d);
        }
    }
}

// matrix kernels: nblk blocks, nin inputs
static void matrices(int nblk, int nin)
{
    int a32 = 32 * nblk * nin, a64 = 64 * nblk * nin, sa = 4 * nblk * nin;

    next("k_quant_rows", nin, 32 * nblk);
    k_quant_rows(floats(a32), nin, 32 * nblk, bytes(a32), floats(nblk * nin));
    next("k_quant_fixed", nin, 64 * nblk);
    k_quant_fixed(floats(a64), nin, 64 * nblk, 0.5f, bytes(a64), bytes(4 * nin));
    next("k_q4_gemm", nblk, nin);
    k_q4_gemm(nblk, bytes(64 * nblk), halves(4 * nblk), bytes(a32), bytes(sa), nin,
              floats(4 * nin), 1024);
    next("k_q8_gemm", nblk, nin);
    k_q8_gemm(nblk, bytes(128 * nblk), halves(4 * nblk), bytes(a32), floats(nblk * nin), nin,
              floats(4 * nin), 1024);
    next("k_n4_gemm", nblk, nin);
    k_n4_gemm(nblk, bytes(128 * nblk), bytes(a64), nin, bytes(16 * nin), 1024);
    next("k_n2_gemm", nblk, nin);
    k_n2_gemm(nblk, bytes(64 * nblk), bytes(a64), nin, bytes(16 * nin), 1024);
    next("k_block_sums", nblk, nin);
    k_block_sums(bytes(a32), floats(nblk * nin), nblk, nin, floats(nblk * nin));
    next("k_offsets_add", nblk, nin);
    k_offsets_add(nblk, halves(4 * nblk), floats(nblk * nin), nin, floats(4 * nin));
    for (int step = 18; step <= 20; step += 2) {
        next("k_repack_q4", nblk, step);
        k_repack_q4(bytes(72 * nblk), bytes((long)4 * nblk * step), 4, nblk, step);
    }
}

// kernels with sizes of their own
static void special(void)
{
    for (int places = 128; places <= 640; places += 128)    // and 384, 640 of the models
        for (int groups = 0; groups <= 3; groups++)
            for (int nh = 1; nh <= 5; nh++) {
                next("k_sketch", groups, places);
                uint8_t *tab = bytes(nh * places * 16);
                for (int i = 0; i < nh * places * 16; i++)
                    tab[i] %= K_ENTRY(places) + 1;
                k_sketch(groups, bytes(groups * places * 16), nh, tab, bytes(64 * nh * groups),
                         places);
            }
    for (int parts = 3; parts <= 5; parts += 2) {
        next("k_turn", parts, 0);
        k_turn(floats(512 * parts), floats(512 * parts), floats(512 * parts), parts);
    }
    next("k_kda_step", 128, 0);
    k_kda_step(floats(128 * 128), floats(128), floats(128), floats(128), floats(128), 0.5f, 0.1f,
               floats(128));
}

int main(void)
{
    long page = sysconf(_SC_PAGESIZE);
    for (int i = 0; i < BUFFERS; i++) {
        uint8_t *p = mmap(NULL, ROOM + 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED || mprotect(p + page, ROOM, PROT_READ | PROT_WRITE)) {
            perror("no memory");
            return 2;
        }
        room[i] = p + page;
    }
    signal(SIGSEGV, fault);
    for (at_start = 0; at_start <= 1; at_start++) {
        for (int n = 0; n <= 70; n++)
            any_length(n);
        for (int i = 0; i <= 9; i++)
            steps(i);
        for (int nblk = 0; nblk <= 9; nblk++)
            for (int nin = 1; nin <= 4; nin++)
                matrices(nblk, nin);
        special();
    }
    return 0;
}
