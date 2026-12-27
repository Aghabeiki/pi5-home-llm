// The model with experts: prepared file, chat memory, one pass over words.
// Only the experts in use are in RAM (moe_store.c); the rest stays in the GGUF.
#ifndef MOE_H
#define MOE_H
#include <stdint.h>

#include "model.h"              // SmeTensor, tensor types, SME_ALIGN

// ---- prepared file (*.sme) ----
#define MOE_MAGIC "SMELNG1"
#define T_Q8 7                  // q8x4 matrix: per 4 rows [nblk*128 w][nblk*4 f16]
#define MOE_LAYERS 64

typedef struct {
    char magic[8];
    uint32_t n_tensor, n_layer, n_vocab, width, n_head, kda_dim, conv, ff_dense;
    uint32_t n_expert, n_used, n_group, n_group_used, ff_expert, ff_shared, n_dense, pad;
    uint32_t q_rank, kv_rank, rope_dim, qk_dim, v_dim, pad2;
    float eps, gate_bound, weight_scale, rope_base;
    uint64_t mla_mask;                      // layers with attention over all words
    uint64_t table_off, tok_off, tok_size;
    uint64_t emb_off, gguf_size;            // the input word list stays in the GGUF
    uint64_t exp_off[MOE_LAYERS][3];        // gate, up, down experts in the GGUF
    uint8_t exp_q41[MOE_LAYERS][3];         // 1: Q4_1, offsets are in the table
    char gguf[512];
} MoeHead;

int moe_convert(const char *gguf, const char *out);

// ---- running ----
#define MOE_BATCH 2048                      // most words in one pass

typedef struct Moe Moe;
typedef struct MoeCtx MoeCtx;

typedef struct {
    long loads, bytes;                      // experts read from the GGUF
    double wait_s;                          // the calculation waited for them
    int in_ram, slots;                      // experts in RAM now, most allowed
} MoeStats;

Moe *moe_open(const char *path);
void moe_close(Moe *m);                     // after all chats are dropped
int moe_vocab(const Moe *m);
int moe_width(const Moe *m);
// Appends nw <= MOE_BATCH words. h gets the last hidden state (width floats, after
// the output norm) of every word with want set, in order. want NULL = none.
// Returns 1 if it was told to stop (moe_stop_when): then the chat is as before.
int moe_forward(MoeCtx *c, const int *words, int nw, const uint8_t *want, float *h);
void moe_scores(Moe *m, const float *h, float *out);    // the whole output list
void moe_score_words(Moe *m, const float *h, const int *id, int n, float *out);
// The short output list (moe_list.c). Words picked per state, 0: the file has no
// sketch. k > 0 sets how many, k = 0 only asks.
int moe_sketch_best(Moe *m, int k);
void moe_sketch(Moe *m, const float *h, int nh);        // nh states, at most 5
// as moe_list_pick: state t of the last moe_sketch, exact scores, number order
int moe_sketch_pick(Moe *m, int t, const uint8_t *allow, int *id, float *score);
// fn is asked between the steps of a batch of more than 64 words; not 0: stop.
typedef int (*moe_stop_fn)(void *arg);
void moe_stop_when(Moe *m, moe_stop_fn fn, void *arg);
void moe_caps(Moe *m, int all, int ram);        // most threads; 0: all of the pool
void moe_trim(Moe *m);                          // give the buffers of long batches back
void moe_tile(int kb);                          // piece of a matrix; 0: the usual 64
int moe_tile_kb(void);
void moe_floats(int on);                        // 1: attention values all in floats (slower)
#define MOE_LOOK_AHEAD 1024                     // bytes the matrix kernels ask for early
void moe_quiet(Moe *m);                         // give experts and file pages back
void moe_wake(Moe *m);                          // read them again (experts: in the background)
// seconds and bytes of the jobs that wait for the RAM, since the last call
void moe_ram_work(Moe *m, double *sec, double *bytes);
void moe_phase(Moe *m, int writing);
// seconds per kind of step (PARTS) and per layer ([2][MOE_LAYERS]); NULL: keep
void moe_times(Moe *m, double *parts, double *layers);
const MoeHead *moe_head(const Moe *m);
const void *moe_tok_block(const Moe *m);        // NULL: none

MoeCtx *moe_ctx_new(Moe *m, int max_words);
int moe_ctx_len(const MoeCtx *c);
const int *moe_ctx_words(const MoeCtx *c);
void moe_ctx_drop(MoeCtx *c);               // give its memory back; no words afterwards
long moe_ctx_bytes(const MoeCtx *c);
// The state of the linear attention cannot go back, so copies of it (marks) are
// kept: one where system text and tools end, and the newest others (at most 2).
// Each also holds the hidden state of its last word, if that was wanted.
void moe_ctx_mark(MoeCtx *c);               // copy the state at the present length
void moe_ctx_mark_begin(MoeCtx *c, int n);  // the beginning ends at n: now, or a mark there
int moe_ctx_begin(const MoeCtx *c);         // where it ends, 0: unknown
void moe_ctx_keep_others(MoeCtx *c, int n); // most marks besides the beginning, 0..2
int moe_ctx_last(const MoeCtx *c, int n, float *h);     // hidden state after n words; 0: not kept
int moe_ctx_copy(const MoeCtx *from, MoeCtx *to, int n);    // the first n words; 0: cannot
int moe_ctx_keeps(const MoeCtx *c, int n);  // longest length <= n that can be restored
int moe_ctx_rewind(MoeCtx *c, int n);       // go there; returns that length
int moe_ctx_save(const MoeCtx *c, int n, const char *file);   // as after n words
int moe_ctx_load(MoeCtx *c, const char *file);

// ---- experts in RAM ----
void moe_loaders(Moe *m, int n);            // loader threads (default 2), before use
void moe_room(Moe *m, long bytes);          // RAM for experts; may change at any time
void moe_warm(Moe *m);                      // fill free room in the background
int moe_warming(Moe *m);                    // is that still going on?
void moe_use_save(Moe *m);                  // scores to <prepared>.use
void moe_stats(Moe *m, MoeStats *s);        // counts since the last call

// ---- for tests ----
// fn gets the values of every layer: "attn" (before adding), "out" (layer output).
typedef void (*moe_probe_fn)(void *arg, const char *name, int layer, const float *x,
                             int width, int n);
void moe_probe(Moe *m, moe_probe_fn fn, void *arg);
// The experts of the last moe_forward: e[layer][word][n_used] (word: of that pass), -1
// where unused.
void moe_chosen(Moe *m, int16_t *e);
// The expert store alone: one block of nw words that uses these experts, as
// e[layer][word][n_used] with the layers that have experts, in order.
void moe_replay(Moe *m, const int16_t *e, int nw);

#endif
