// The made-up model with experts for tests (small_ling.c).
#ifndef SMALL_LING_H
#define SMALL_LING_H

#define SMALL_WORDS 4096
#define SMALL_LAYERS 5          // 0: plain, 1..4: with experts; 1 and 4 attend to all words
#define SMALL_EXPERTS 32        // per layer

void small_ling(const char *sme, const char *gguf);

#endif
