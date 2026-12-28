// What the two converters share: reading GGUF, writing the converted file.
#ifndef CONVERT_H
#define CONVERT_H
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "model.h"

#define die(...) (fprintf(stderr, "convert: " __VA_ARGS__), fputc('\n', stderr), exit(1))

enum { G_F32 = 0, G_F16 = 1, G_Q4_0 = 2, G_Q6_K = 14 };

typedef struct { char name[64]; int type; uint64_t ne[3], off; } GTensor;
typedef struct { char key[96]; int type; const uint8_t *val; } GKey;
typedef struct {
    const uint8_t *map, *p, *end;
    uint64_t size, data;
    GTensor *t; int nt;
    GKey *k; int nk;
} Gguf;

void gguf_open(Gguf *g, const char *path);
double key_num(const Gguf *g, const char *suffix);
uint64_t key_mask(const Gguf *g, const char *suffix);
const GTensor *find(const Gguf *g, const char *name, int type);
const uint8_t *tdata(const Gguf *g, const GTensor *t);
// n values of a Q6_K row (ggml block_q6_K: 210 bytes for 256 values) as floats
void q6k_row(const uint8_t *block, float *y, int n);

// gives row w of the output list as floats
typedef void (*row_fn)(void *from, int w, float *x);

typedef struct {
    FILE *f;
    SmeTensor tab[1400];
    int n;
    const char *path;
    char tmp[PATH_MAX];
    struct {                    // the sketch of the output list: worked out by w_finish
        row_fn row_of;          // NULL: none
        void *from;
        int first, width, words, sample;        // first: its place in tab
    } sk;
} Out;

void w_begin(Out *o, const char *path);
void put(Out *o, const void *p, size_t n);
uint64_t pad_to(Out *o, uint64_t border);
SmeTensor *entry(Out *o, const char *name, int type, uint32_t rows, uint32_t cols);
void end_entry(Out *o, SmeTensor *t);
void w_f32(Out *o, const Gguf *g, const char *name, const char *as);
void w_q4(Out *o, const Gguf *g, const char *name, const char *as);
void w_helper(Out *o, const Gguf *a, const SmeHead *h, int test);
// Keeps room for the sketch of a list of n words; `from` must stay until w_finish.
// Its main directions are those of the model's final states when it reads
// sample.txt (sample = 1, Gemma) or those of the list itself.
void w_sketch(Out *o, int width, int n, int sample, row_fn row_of, void *from);
void w_end(Out *o, SmeHead *h, const char *tok_from, int test);
// tensor table, header, sketch; then the file gets its name
void w_finish(Out *o, const void *head, size_t bytes);

int sme_convert_phone(const char *source, const char *helper, const char *out);

#endif
