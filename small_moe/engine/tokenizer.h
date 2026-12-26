/* Gemma 4 tokenizer, the same rules as llama.cpp (tokenizer "gemma4").
 *
 * tok_pack reads the GGUF and writes one block without pointers. The block can
 * be mapped read-only at any 8-byte aligned address (put it on an 8-byte border
 * inside a bigger file). tok_open does not copy it. */
#ifndef TOKENIZER_H
#define TOKENIZER_H
#include <stdint.h>
#include <stdio.h>

typedef struct Tok Tok;

/* Largest result of tok_decode, with the closing 0. */
#define TOK_PIECE_MAX 256

/* Write the block to f at its current position. 0 = ok, -1 = error (message on stderr). */
int tok_pack(const char *gguf_path, FILE *f);

/* NULL if the block is not a tokenizer block. The block must stay mapped. */
Tok *tok_open(const void *block);
void tok_close(Tok *t);

/* Text (valid UTF-8, ends at the first 0) to word numbers.
 * special = 1: texts such as "<bos>" or "<|turn>" become their one number.
 * No <bos> is added: the chat text from the app already starts with "<bos>".
 * Returns the number of words; only the first max are written to out
 * (call with max 0 to count). -1 = out of memory. */
int tok_encode(const Tok *t, const char *text, int special, int *out, int max);

/* Bytes of one word into out (TOK_PIECE_MAX bytes), closed with 0; returns the
 * length. One word can be a part of a UTF-8 letter: join before showing.
 * Special words give their own text. 0 for a number outside the list. */
int tok_decode(const Tok *t, int id, char *out);

int tok_count(const Tok *t);              /* 262144 */
int tok_bos(const Tok *t);                /* 2 */
int tok_is_end(const Tok *t, int id);     /* 1 for <eos>, <turn|>, <|tool_response> */
size_t tok_block_size(const Tok *t);      /* bytes written by tok_pack */

#endif
