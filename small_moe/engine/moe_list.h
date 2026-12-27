// The short output list of the model with experts: instead of reading every row
// of the output list for every written word, 32 main directions and one sign
// bit per value rank all words, and only the best k get their exact score.
#ifndef MOE_LIST_H
#define MOE_LIST_H
#include <stddef.h>
#include <stdint.h>

#include "model.h"              // SmeTensor

#define MOE_LIST_STATES 5       // most states of one pass
#define MOE_LIST_BEST 512       // default k: loses about 1 chance in 100,000 per word (256: 7)

typedef struct MoeList MoeList;

// tab, n_tensor, map, size: the mapped prepared file. NULL: the file has no
// (usable) sketch, take the full list. The file must have the matrix "output".
MoeList *moe_list_open(const SmeTensor *tab, int n_tensor, const uint8_t *map, size_t size);
void moe_list_close(MoeList *l);                // NULL is allowed
void moe_list_best(MoeList *l, int k);          // words scored exactly per state
int moe_list_k(const MoeList *l);
int moe_list_vocab(const MoeList *l);

// cap: most threads, as for moe.c's jobs that wait for the RAM (< 2: the
// caller alone). The return values are the bytes of the file that were read.

// h[nh][1536]: final states after the output norm, 1 <= nh <= MOE_LIST_STATES.
// Estimates every word for every state.
long moe_list_pass(MoeList *l, const float *h, int nh, int cap);
// The best k words of state t of the last pass, only those with allow[word]
// (NULL: every word): numbers ascending in id, exact scores in score (both of
// room k). Returns how many; *bytes (may be NULL) is added to.
int moe_list_pick(MoeList *l, int t, const uint8_t *allow, int *id, float *score, long *bytes);
// exact scores of the given words for one state; the same bits as the full list
long moe_list_exact(const MoeList *l, const float *h, const int *id, int n, float *out);
// the whole list for one state, out[vocab]
long moe_list_full(const MoeList *l, const float *h, float *out, int cap);

#endif
