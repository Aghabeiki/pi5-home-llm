// The model: converted file format, chat memory, one pass over words, helper.
#ifndef MODEL_H
#define MODEL_H
#include <stdint.h>
#include "tokenizer.h"

// ---- converted file (gemma.sme) ----
#define SME_MAGIC "SMEG4v2"
#define SME_ALIGN 16384

// floats, q4x4 matrix, int8 rows, bytes; of the phone model: 4- and 2-bit
// matrices without scales inside, 2-bit rows followed by one scale per row
enum { T_F32 = 0, T_Q4 = 1, T_I8 = 2, T_RAW = 3, T_N4 = 4, T_N2 = 5, T_N2R = 6 };

typedef struct {
    char name[48];
    uint32_t type, rows, cols, pad;
    uint64_t off, size;                     // T_I8: rows*cols int8, then rows floats
} SmeTensor;                                // T_Q4: per 4 rows [nblk*64 w][nblk*4 f16]

typedef struct {
    char magic[8];
    uint32_t n_tensor, n_layer, n_vocab, width, n_ple, n_head, n_own, window;
    uint32_t d_sliding, d_full, a_layer, a_width, a_head;
    uint32_t sliding_mask_lo, sliding_mask_hi, a_sliding_mask;
    float eps, base_sliding, base_full, softcap;
    uint64_t table_off, tok_off, tok_size;
    uint64_t emb_off, ple_off, gguf_size;   // Q6_K tables inside the GGUF
    char gguf[512];                         // the source file of the two tables
    uint32_t n_kv, spare;                   // key/value heads, also of the helper; 0 (older files): 1
} SmeHead;

int sme_convert(const char *gguf, const char *helper, const char *out);

// ---- running ----
#define BATCH 32                            // most words in one pass

typedef struct Model Model;
typedef struct Ctx Ctx;

Model *model_open(const char *path);
const Tok *model_tok(const Model *m);
int model_vocab(const Model *m);
int model_width(const Model *m);
int model_list(Model *m, const char *file); // word list; NULL = all words
void model_quiet(Model *m);                 // give the weight pages back
void model_wake(Model *m);
void model_info(const Model *m);            // weights touched per word

Ctx *ctx_new(Model *m, int max_words);
int ctx_len(const Ctx *c);
const int *ctx_words(const Ctx *c);
int ctx_keeps(const Ctx *c, int n);         // what ctx_rewind(c, n) would keep
int ctx_rewind(Ctx *c, int n);              // keep n words; returns n, or 0 if lost
int ctx_top(const Ctx *c);                  // most words since it was last empty of memory
void ctx_drop(Ctx *c);                      // give its memory back; no words afterwards
// Appends nw <= BATCH words. h gets the last hidden state (width floats) of
// every word with want set, in order. want NULL = none.
void model_forward(Ctx *c, const int *words, int nw, const uint8_t *want, float *h);
// The output list. model_pass takes the hidden states of one pass (1..5, they
// must stay until the last pick); model_pick then gives the candidates of state
// t with their exact scores before the final soft cap, in number order. allow:
// one byte per word, 0 = not this word (NULL: all). full: the whole int8 list
// instead of the sketch.
typedef struct { int n; int *id; float *score; } Words;  // room for every word
void model_pass(Model *m, const float *h, int nh, int full);
void model_pick(Model *m, int t, const uint8_t *allow, Words *w);
void model_exact(Model *m, int t, const int *id, int n, float *score);
void model_best(Model *m, int k);           // words scored exactly per state
// Most threads in one job (0: the whole pool): "all" for every job, "ram" also
// for those that wait for the RAM (matrices for few words, the helper's list).
void model_caps(Model *m, int all, int ram);
void model_tile(Model *m, int kb);          // weight bytes of a piece of a matrix
void model_prefetch(Model *m, int bytes);   // look-ahead in the weights, 0: none
void model_att_floats(Model *m, int on);    // 1: attention values all in floats (slower)
// Seconds and weight bytes of the RAM jobs since the last call.
void model_ram_work(Model *m, double *sec, double *bytes);
// Seconds of the main thread per kind of step since the last call.
enum { PART_MATRIX, PART_ATTENTION, PART_SKETCH, PART_EXACT, PART_HELPER, PART_WORDS, PARTS };
void model_parts(Model *m, double *sec);    // sec[PARTS]
// Numbers for the debug log. Nothing is counted while it is off.
#define MODEL_LAYERS 64
typedef struct {
    double layer_s[2][MODEL_LAYERS];        // reading, writing
    // weight bytes read and the seconds for them: matrices, the helper's
    // matrices, the output list's sketch
    double matrix_bytes, helper_bytes, helper_matrix_s, sketch_bytes, sketch_s;
    double busy[MODEL_LAYERS];              // seconds of work per thread
    long jobs, pread_bytes;
} ModelStats;
void model_debug(Model *m, int on);
void model_phase(Model *m, int writing);
void model_stats(Model *m, ModelStats *s);  // since the last call
int model_layers(const Model *m);
long model_tile_kb(const Model *m);
long model_look_ahead(const Model *m);      // prefetch bytes
long ctx_bytes(const Ctx *c);               // memory of the chat memory
float model_softcap(const Model *m);
// Helper: up to n guesses after `last` (not yet in the chat memory). h_prev is
// the hidden state that chose `last`. Returns the number of guesses.
int model_draft(Ctx *c, int last, const float *h_prev, int n, int *guess);
int ctx_save(const Ctx *c, const char *file);
int ctx_load(Ctx *c, const char *file);

#endif
