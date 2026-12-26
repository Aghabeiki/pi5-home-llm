/* Gemma 4 tokenizer. See tokenizer.h.
 *
 * Rules (llama.cpp, llama-vocab.cpp, pre-tokenizer "gemma4"):
 * 1. special token texts are cut out first, longest first;
 * 2. every space becomes U+2581;
 * 3. the rest is split into runs of newlines and runs of other bytes;
 * 4. BPE merges on each run, lowest rank first, leftmost first;
 * 5. a piece that is not a token is written as byte tokens <0xXX>. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "tokenizer.h"

#include <stdlib.h>
#include <string.h>

#define MAGIC 0x314b4f54u /* "TOK1" */
#define T_UNKNOWN 2
#define T_CONTROL 3
#define T_USER 4
#define T_BYTE 6
#define MAX_SPECIAL 64

typedef struct {
    uint32_t magic, size, n_tokens, n_merges;
    uint32_t hash_bits, n_special, bos, pad;
    uint32_t end_ids[4];
    uint32_t byte_ids[256];
    uint32_t special[MAX_SPECIAL]; /* longest text first */
    /* offsets from the start of the block */
    uint32_t text_off, text_pool, types, hash, merge_off, merges;
} Head;

typedef struct { uint32_t right, rank; } Merge;

struct Tok {
    const Head *h;
    const uint32_t *text_off, *hash, *merge_off;
    const char *pool;
    const uint8_t *types;
    const Merge *merges;
};

static uint32_t hash_bytes(const char *s, size_t n)
{
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++)
        h = (h ^ (uint8_t)s[i]) * 16777619u;
    return h ^ (h >> 15);
}

/* Number of the token with exactly these bytes, or -1. */
static int find(const char *pool, const uint32_t *off, const uint32_t *hash,
                uint32_t bits, const char *s, size_t n)
{
    uint32_t mask = (1u << bits) - 1;
    for (uint32_t i = hash_bytes(s, n) & mask; hash[i]; i = (i + 1) & mask) {
        uint32_t id = hash[i] - 1;
        /* every text in the pool is followed by one 0 byte */
        if (off[id + 1] - off[id] - 1 == n && !memcmp(pool + off[id], s, n))
            return (int)id;
    }
    return -1;
}

static int lookup(const Tok *t, const char *s, size_t n)
{
    return find(t->pool, t->text_off, t->hash, t->h->hash_bits, s, n);
}

/* ---- reading the GGUF ---- */

typedef struct { FILE *f; int bad; } In;
typedef struct { char *p; size_t n, cap; } Pool;

static void get(In *in, void *p, size_t n)
{
    if (in->bad || fread(p, 1, n, in->f) != n) {
        in->bad = 1;
        memset(p, 0, n);
    }
}

static uint32_t get32(In *in) { uint32_t v; get(in, &v, 4); return v; }
static uint64_t get64(In *in) { uint64_t v; get(in, &v, 8); return v; }

static void skip(In *in, uint64_t n)
{
    if (n > (1u << 30) || fseek(in->f, (long)n, SEEK_CUR))
        in->bad = 1;
}

/* Read one string into the pool, followed by 0. Returns its length. */
static size_t get_str(In *in, Pool *p)
{
    uint64_t n = get64(in);
    if (in->bad || n > 1u << 20) {
        in->bad = 1;
        return 0;
    }
    if (p->n + n + 1 > p->cap) {
        size_t cap = (p->n + n + 1) * 2 + 4096;
        char *q = realloc(p->p, cap);
        if (!q) {
            in->bad = 1;
            return 0;
        }
        p->p = q;
        p->cap = cap;
    }
    get(in, p->p + p->n, n);
    p->p[p->n + n] = 0;
    p->n += n + 1;
    return n;
}

static void skip_value(In *in, uint32_t type, int depth)
{
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (type == 8) {
        skip(in, get64(in));
    } else if (type == 9 && depth < 4) {
        uint32_t sub = get32(in);
        uint64_t n = get64(in);
        if (sub < 13 && size[sub])
            skip(in, n * size[sub]);
        else
            for (uint64_t i = 0; i < n && !in->bad; i++)
                skip_value(in, sub, depth + 1);
    } else if (type < 13 && size[type]) {
        skip(in, size[type]);
    } else {
        in->bad = 1;
    }
}

typedef struct {
    Pool text, merges;
    uint32_t n_tokens, n_merges;
    uint32_t *off;     /* n_tokens + 1 offsets into text */
    uint32_t *moff;    /* n_merges offsets into merges */
    int32_t *types;
} Vocab;

static int read_strings(In *in, Pool *pool, uint32_t *count, uint32_t **off)
{
    uint32_t sub = get32(in);
    uint64_t n = get64(in);
    if (in->bad || sub != 8 || n > 1u << 22)
        return -1;
    *off = malloc((n + 1) * sizeof **off);
    if (!*off)
        return -1;
    for (uint64_t i = 0; i < n && !in->bad; i++) {
        (*off)[i] = (uint32_t)pool->n;
        get_str(in, pool);
    }
    (*off)[n] = (uint32_t)pool->n;
    *count = (uint32_t)n;
    return in->bad ? -1 : 0;
}

static int read_vocab(const char *path, Vocab *v)
{
    In in = {fopen(path, "rb"), 0};
    Pool key = {0};
    uint32_t n_types = 0;
    if (!in.f) {
        perror(path);
        return -1;
    }
    if (get32(&in) != 0x46554747u || get32(&in) < 2)
        in.bad = 1;
    get64(&in); /* tensors */
    uint64_t n_kv = get64(&in);
    for (uint64_t i = 0; i < n_kv && !in.bad; i++) {
        key.n = 0;
        get_str(&in, &key);
        if (in.bad)
            break;
        uint32_t type = get32(&in);
        if (type == 9 && !strcmp(key.p, "tokenizer.ggml.tokens")) {
            if (read_strings(&in, &v->text, &v->n_tokens, &v->off))
                in.bad = 1;
        } else if (type == 9 && !strcmp(key.p, "tokenizer.ggml.merges")) {
            if (read_strings(&in, &v->merges, &v->n_merges, &v->moff))
                in.bad = 1;
        } else if (type == 9 && !strcmp(key.p, "tokenizer.ggml.token_type")) {
            uint32_t sub = get32(&in);
            uint64_t n = get64(&in);
            if ((sub != 5 && sub != 4) || n > 1u << 22) {
                in.bad = 1;
                break;
            }
            v->types = malloc(n * 4 + 4);
            if (!v->types) {
                in.bad = 1;
                break;
            }
            get(&in, v->types, n * 4);
            n_types = (uint32_t)n;
        } else {
            skip_value(&in, type, 0);
        }
    }
    free(key.p);
    fclose(in.f);
    if (in.bad || !v->n_tokens || !v->n_merges || n_types != v->n_tokens) {
        fprintf(stderr, "tokenizer: %s: no readable gemma4 word list\n", path);
        return -1;
    }
    return 0;
}

/* ---- packing ---- */

typedef struct { uint32_t left, right, rank; } Triple;

static int by_pair(const void *a, const void *b)
{
    const Triple *x = a, *y = b;
    if (x->left != y->left)
        return x->left < y->left ? -1 : 1;
    if (x->right != y->right)
        return x->right < y->right ? -1 : 1;
    return x->rank < y->rank ? -1 : x->rank > y->rank;
}

static uint32_t align8(uint32_t x) { return (x + 7) & ~7u; }

static int put(FILE *f, const void *p, size_t n)
{
    static const char zero[8];
    if (fwrite(p, 1, n, f) != n)
        return -1;
    size_t pad = align8((uint32_t)n) - n;
    return fwrite(zero, 1, pad, f) == pad ? 0 : -1;
}

int tok_pack(const char *gguf_path, FILE *f)
{
    Vocab v = {0};
    uint32_t *hash = NULL, *merge_off = NULL;
    uint8_t *types = NULL;
    Triple *tri = NULL;
    Merge *merges = NULL;
    Head h = {0};
    int rc = -1;

    if (read_vocab(gguf_path, &v))
        goto out;

    uint32_t n = v.n_tokens, bits = 1;
    while ((1u << bits) < n * 2)
        bits++;
    hash = calloc(1u << bits, 4);
    types = malloc(n);
    tri = malloc((size_t)v.n_merges * sizeof *tri);
    merges = malloc((size_t)v.n_merges * sizeof *merges);
    merge_off = calloc(n + 1, 4);
    if (!hash || !types || !tri || !merges || !merge_off)
        goto out;

    uint32_t mask = (1u << bits) - 1, n_end = 0;
    for (uint32_t id = 0; id < n; id++) {
        const char *s = v.text.p + v.off[id];
        size_t len = v.off[id + 1] - v.off[id] - 1;
        types[id] = (uint8_t)v.types[id];
        if (len >= TOK_PIECE_MAX) {
            fprintf(stderr, "tokenizer: token %u is too long\n", id);
            goto out;
        }
        uint32_t i = hash_bytes(s, len) & mask;
        while (hash[i])
            i = (i + 1) & mask;
        if (find(v.text.p, v.off, hash, bits, s, len) < 0)
            hash[i] = id + 1;
        if (types[id] == T_CONTROL || types[id] == T_USER || types[id] == T_UNKNOWN) {
            if (h.n_special == MAX_SPECIAL || !len) {
                fprintf(stderr, "tokenizer: too many special tokens\n");
                goto out;
            }
            /* insert, longest first */
            uint32_t k = h.n_special++;
            while (k && v.off[h.special[k - 1] + 1] - v.off[h.special[k - 1]] - 1 < len) {
                h.special[k] = h.special[k - 1];
                k--;
            }
            h.special[k] = id;
        }
        if (!strcmp(s, "<bos>"))
            h.bos = id;
        if (n_end < 4 && (!strcmp(s, "<eos>") || !strcmp(s, "<turn|>") ||
                          !strcmp(s, "<|tool_response>")))
            h.end_ids[n_end++] = id;
    }
    while (n_end < 4)
        h.end_ids[n_end++] = UINT32_MAX;
    for (int b = 0; b < 256; b++) {
        char name[8];
        snprintf(name, sizeof name, "<0x%02X>", b);
        int id = find(v.text.p, v.off, hash, bits, name, 6);
        if (id < 0) {
            fprintf(stderr, "tokenizer: byte token %s is missing\n", name);
            goto out;
        }
        h.byte_ids[b] = (uint32_t)id;
    }

    uint32_t m = 0;
    for (uint32_t r = 0; r < v.n_merges; r++) {
        const char *s = v.merges.p + v.moff[r];
        const char *sep = *s ? strchr(s + 1, ' ') : NULL;
        if (!sep)
            continue;
        int a = find(v.text.p, v.off, hash, bits, s, (size_t)(sep - s));
        int b = find(v.text.p, v.off, hash, bits, sep + 1, strlen(sep + 1));
        char both[2 * TOK_PIECE_MAX];
        size_t la = (size_t)(sep - s), lb = strlen(sep + 1);
        int ok = a >= 0 && b >= 0;
        if (ok) {
            memcpy(both, s, la);
            memcpy(both + la, sep + 1, lb);
            ok = find(v.text.p, v.off, hash, bits, both, la + lb) >= 0;
        }
        if (!ok) { /* does not happen with Gemma 4: say so instead of going wrong */
            fprintf(stderr, "tokenizer: merge %u does not fit the word list\n", r);
            goto out;
        }
        tri[m].left = (uint32_t)a;
        tri[m].right = (uint32_t)b;
        tri[m++].rank = r;
    }
    qsort(tri, m, sizeof *tri, by_pair);
    uint32_t kept = 0;
    for (uint32_t i = 0; i < m; i++) {
        if (i && tri[i].left == tri[i - 1].left && tri[i].right == tri[i - 1].right)
            continue;
        merges[kept].right = tri[i].right;
        merges[kept++].rank = tri[i].rank;
        merge_off[tri[i].left + 1]++;
    }
    for (uint32_t i = 0; i < n; i++)
        merge_off[i + 1] += merge_off[i];

    h.magic = MAGIC;
    h.n_tokens = n;
    h.n_merges = kept;
    h.hash_bits = bits;
    h.text_off = align8(sizeof h);
    h.text_pool = h.text_off + align8((n + 1) * 4);
    h.types = h.text_pool + align8((uint32_t)v.text.n);
    h.hash = h.types + align8(n);
    h.merge_off = h.hash + align8(4u << bits);
    h.merges = h.merge_off + align8((n + 1) * 4);
    h.size = h.merges + align8(kept * (uint32_t)sizeof *merges);

    if (put(f, &h, sizeof h) || put(f, v.off, (size_t)(n + 1) * 4) ||
        put(f, v.text.p, v.text.n) || put(f, types, n) || put(f, hash, (size_t)4 << bits) ||
        put(f, merge_off, (size_t)(n + 1) * 4) || put(f, merges, (size_t)kept * sizeof *merges)) {
        perror("tokenizer: write");
        goto out;
    }
    rc = 0;
out:
    free(v.text.p);
    free(v.merges.p);
    free(v.off);
    free(v.moff);
    free(v.types);
    free(hash);
    free(types);
    free(tri);
    free(merges);
    free(merge_off);
    return rc;
}

/* ---- using the block ---- */

Tok *tok_open(const void *block)
{
    const Head *h = block;
    if (!block || ((uintptr_t)block & 7) || h->magic != MAGIC)
        return NULL;
    Tok *t = malloc(sizeof *t);
    if (!t)
        return NULL;
    const char *p = block;
    t->h = h;
    t->text_off = (const uint32_t *)(p + h->text_off);
    t->pool = p + h->text_pool;
    t->types = (const uint8_t *)(p + h->types);
    t->hash = (const uint32_t *)(p + h->hash);
    t->merge_off = (const uint32_t *)(p + h->merge_off);
    t->merges = (const Merge *)(p + h->merges);
    return t;
}

void tok_close(Tok *t) { free(t); }
int tok_count(const Tok *t) { return (int)t->h->n_tokens; }
int tok_bos(const Tok *t) { return (int)t->h->bos; }
size_t tok_block_size(const Tok *t) { return t->h->size; }

int tok_is_end(const Tok *t, int id)
{
    for (int i = 0; i < 4; i++)
        if ((uint32_t)id == t->h->end_ids[i])
            return 1;
    return 0;
}

int tok_decode(const Tok *t, int id, char *out)
{
    out[0] = 0;
    if (id < 0 || (uint32_t)id >= t->h->n_tokens)
        return 0;
    const char *s = t->pool + t->text_off[id];
    int n = (int)(t->text_off[id + 1] - t->text_off[id] - 1), m = 0;
    if (t->types[id] == T_BYTE && n == 6) {
        out[0] = (char)strtol(s + 3, NULL, 16);
        out[1] = 0;
        return 1;
    }
    for (int i = 0; i < n; i++) {
        if (t->types[id] == 1 && i + 2 < n && !memcmp(s + i, "\xe2\x96\x81", 3)) {
            out[m++] = ' ';
            i += 2;
        } else {
            out[m++] = s[i];
        }
    }
    out[m] = 0;
    return m;
}

typedef struct { int start, len, prev, next, id; } Sym;
typedef struct { uint32_t rank; int left, right, len; } Pair;

typedef struct {
    int *out, max, count, special;
    Sym *sym;
    Pair *heap;
    int n_heap;
} Work;

static void emit(Work *w, int id)
{
    if (w->count < w->max)
        w->out[w->count] = id;
    w->count++;
}

static int before(const Pair *a, const Pair *b)
{
    return a->rank != b->rank ? a->rank < b->rank : a->left < b->left;
}

static void push(Work *w, Pair p)
{
    int i = w->n_heap++;
    while (i && before(&p, &w->heap[(i - 1) / 2])) {
        w->heap[i] = w->heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    w->heap[i] = p;
}

static Pair pop(Work *w)
{
    Pair top = w->heap[0], last = w->heap[--w->n_heap];
    int i = 0, c;
    while ((c = 2 * i + 1) < w->n_heap) {
        if (c + 1 < w->n_heap && before(&w->heap[c + 1], &w->heap[c]))
            c++;
        if (!before(&w->heap[c], &last))
            break;
        w->heap[i] = w->heap[c];
        i = c;
    }
    w->heap[i] = last;
    return top;
}

static void add_pair(const Tok *t, Work *w, int left, int right)
{
    if (left < 0 || right < 0)
        return;
    int a = w->sym[left].id, b = w->sym[right].id;
    if (a < 0 || b < 0)
        return;
    uint32_t lo = t->merge_off[a], hi = t->merge_off[a + 1];
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (t->merges[mid].right < (uint32_t)b)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < t->merge_off[a + 1] && t->merges[lo].right == (uint32_t)b)
        push(w, (Pair){t->merges[lo].rank, left, right, w->sym[left].len + w->sym[right].len});
}

static int utf8_len(uint8_t c)
{
    static const uint8_t len[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return len[c >> 4];
}

/* One run without a change between newline and other bytes. */
static void run(const Tok *t, Work *w, const char *s, int n)
{
    if (s[0] == '\n') {
        int id = lookup(t, s, (size_t)n);
        if (id >= 0) {
            emit(w, id);
            return;
        }
    }
    int count = 0;
    for (int off = 0; off < n;) {
        int len = utf8_len((uint8_t)s[off]);
        if (len > n - off)
            len = n - off;
        w->sym[count] = (Sym){off, len, count - 1, count + 1, lookup(t, s + off, (size_t)len)};
        off += len;
        count++;
    }
    w->sym[count - 1].next = -1;
    w->n_heap = 0;
    for (int i = 1; i < count; i++)
        add_pair(t, w, i - 1, i);
    while (w->n_heap) {
        Pair p = pop(w);
        Sym *l = &w->sym[p.left], *r = &w->sym[p.right];
        if (!l->len || !r->len || l->len + r->len != p.len)
            continue;
        l->len += r->len;
        r->len = 0;
        l->next = r->next;
        if (r->next >= 0)
            w->sym[r->next].prev = p.left;
        l->id = lookup(t, s + l->start, (size_t)l->len);
        add_pair(t, w, l->prev, p.left);
        add_pair(t, w, p.left, l->next);
    }
    for (int i = 0; i >= 0; i = w->sym[i].next) {
        const Sym *y = &w->sym[i];
        if (y->id >= 0)
            emit(w, y->id);
        else
            for (int k = 0; k < y->len; k++)
                emit(w, (int)t->h->byte_ids[(uint8_t)s[y->start + k]]);
    }
}

/* Text without special tokens. */
static int plain(const Tok *t, Work *w, const char *s, size_t n)
{
    if (!n)
        return 0;
    size_t spaces = 0;
    for (size_t i = 0; i < n; i++)
        spaces += s[i] == ' ';
    size_t len = n + 2 * spaces;
    if (len > 1u << 24)
        return -1;
    char *e = malloc(len);
    if (!e)
        return -1;
    for (size_t i = 0, j = 0; i < n; i++) {
        if (s[i] == ' ') {
            memcpy(e + j, "\xe2\x96\x81", 3);
            j += 3;
        } else {
            e[j++] = s[i];
        }
    }
    /* room for the longest run */
    size_t longest = 0;
    for (size_t i = 0, a = 0; i <= len; i++)
        if (i == len || (i && (e[i] == '\n') != (e[i - 1] == '\n'))) {
            if (i - a > longest)
                longest = i - a;
            a = i;
        }
    w->sym = malloc(longest * sizeof *w->sym);
    w->heap = malloc((3 * longest + 1) * sizeof *w->heap);
    if (w->sym && w->heap)
        for (size_t i = 1, a = 0; i <= len; i++)
            if (i == len || (e[i] == '\n') != (e[i - 1] == '\n')) {
                run(t, w, e + a, (int)(i - a));
                a = i;
            }
    int rc = w->sym && w->heap ? 0 : -1;
    free(w->sym);
    free(w->heap);
    free(e);
    return rc;
}

/* Cut out special token number k, then the next ones in what is left. */
static int split(const Tok *t, Work *w, const char *s, size_t n, uint32_t k)
{
    if (k == t->h->n_special)
        return plain(t, w, s, n);
    uint32_t id = t->h->special[k];
    if (!w->special && t->types[id] != T_USER) /* control words are plain text then */
        return split(t, w, s, n, k + 1);
    const char *name = t->pool + t->text_off[id];
    size_t len = t->text_off[id + 1] - t->text_off[id] - 1;
    while (n) {
        const char *hit = memmem(s, n, name, len);
        if (!hit)
            break;
        if (split(t, w, s, (size_t)(hit - s), k + 1))
            return -1;
        emit(w, (int)id);
        n -= (size_t)(hit - s) + len;
        s = hit + len;
    }
    return n ? split(t, w, s, n, k + 1) : 0;
}

int tok_encode(const Tok *t, const char *text, int special, int *out, int max)
{
    Work w = {.out = out, .max = max, .special = special};
    size_t n = strlen(text);
    if (split(t, &w, text, n, 0))
        return -1;
    return w.count;
}
