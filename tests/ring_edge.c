// The oldest place a chat of Gemma can go back to: read H words, go back as far
// as the engine says it can, read on, and compare every state with those of one
// plain run. One word too many and the words of the sliding window are gone.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "pool.h"

#define ALL 3300
#define BACK 2048           // words a chat can at least go back

static int words[ALL];

static int piece(int left) { return left < BATCH ? left : BATCH; }

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    pool_start(4);
    Model *m = model_open(argv[1]);
    if (!m)
        return 2;
    size_t W = model_width(m);
    for (int i = 0; i < ALL; i++)
        words[i] = (i * 7919 + i / 13) % model_vocab(m);
    static uint8_t all[BATCH];
    memset(all, 1, sizeof all);
    float *ref = malloc(ALL * W * 4), *h = malloc(BATCH * W * 4);
    Ctx *plain = ctx_new(m, ALL), *c = ctx_new(m, 8192);
    for (int p = 0; p < ALL; p += piece(ALL - p))
        model_forward(plain, words + p, piece(ALL - p), all, ref + p * W);

    // around the first length at which words leave the memory
    static const int read[] = { 2559, 2560, 2561, 2592, 2700, 3200 };
    int bad = 0;
    for (size_t k = 0; k < sizeof read / sizeof *read; k++) {
        int H = read[k], n = 1;
        ctx_drop(c);
        for (int p = 0; p < H; p += piece(H - p))
            model_forward(c, words + p, piece(H - p), NULL, h);
        while (n < H && !ctx_keeps(c, n))       // the first place that is kept
            n++;
        int got = ctx_rewind(c, n), same = got == n;
        for (int p = n; same && p < n + 3 * BATCH; p += BATCH) {
            model_forward(c, words + p, BATCH, all, h);
            same = !memcmp(h, ref + p * W, BATCH * W * 4);
        }
        int far = H - n >= (H < BACK ? H - 1 : BACK);
        printf("read %d: back to %d, %s\n", H, n, !same ? "OTHER STATES" : far ? "ok" : "TOO SHORT A WAY");
        bad += !same || !far;
    }
    return bad != 0;
}
