// The experts that are in RAM, the threads that fetch the others, and which
// ones stay. One expert = gate, up and down of one layer in one piece of RAM.
#ifndef MOE_STORE_H
#define MOE_STORE_H
#include <stddef.h>
#include <stdint.h>

#define STORE_PART 442368               // one matrix as q4x4 (512 x 1536)
#define STORE_SLOT (3 * STORE_PART)     // 81 pages of 16 KB
#define STORE_MIN 64                    // fewest experts in RAM

typedef struct Store Store;

// n experts; off[3e + i] is the file place of matrix i of expert e (0: this
// expert does not exist), q41[3e + i] says Q4_1. Rows and columns of the three
// matrices are given once.
Store *store_open(const char *gguf, int n, const uint64_t *off, const uint8_t *q41,
                  const int rows[3], const int cols[3]);
void store_close(Store *s);
void store_loaders(Store *s, int n);
void store_room(Store *s, long bytes);
void store_warm(Store *s);
// Expert e was used: its score grows by add at word `now` (and fades with time).
void store_used(Store *s, int e, double add, double now);
void store_scores(Store *s, double now, double *score);         // all n, faded to now
void store_set_scores(Store *s, const double *score, double now);
// One round: takes as many of the experts e[0..n) as there is room for, moves
// those to the front of e, holds them and asks the loaders for the missing ones.
// Returns how many.
int store_want(Store *s, int *e, int n);
// Waits until at least one expert of the round is ready and not yet handed out;
// writes them into out, returns how many, 0 after the last one.
int store_ready(Store *s, int *out);
const uint8_t *store_mem(const Store *s, int e);
void store_done(Store *s);                                      // let the round go
void store_counts(Store *s, long *loads, long *bytes, double *wait, int *in_ram, int *slots);

#endif
