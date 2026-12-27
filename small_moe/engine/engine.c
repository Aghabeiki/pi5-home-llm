// sme: convert the model, or run it with one JSON line in and JSON lines out.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <stdio.h>
#ifdef __aarch64__
#include <sys/auxv.h>
#endif
#include <sys/resource.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "model.h"
#include "pool.h"

#define MAX_GUESS 4
#define MAX_TOPK 512
#define USEFUL 64                   // words; less in common is not worth choosing a chat for
#define SPARE 2560                  // words both chats may hold beyond one context
#define PROGRESS_S 2                // a long read says this often how far it is
#define NO_PROCESSOR 78             // exit code: the processor lacks instructions

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// ---- JSON ----
typedef struct J {
    char type;                  // {[ "string" n(umber) t f 0(null)
    char *key, *str;
    double num;
    struct J *child, *next;
} J;

static void json_free(J *j)
{
    while (j) {
        J *next = j->next;
        json_free(j->child);
        free(j->key);
        free(j->str);
        free(j);
        j = next;
    }
}

static void space(const char **p)
{
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n')
        ++*p;
}

static int hex4(const char *p)
{
    int v = 0;
    for (int i = 0; i < 4; i++) {
        int c = p[i];
        int d = c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : -1;
        if (d < 0)
            return -1;
        v = v * 16 + d;
    }
    return v;
}

static int utf8_put(char *o, unsigned c)
{
    if (c < 0x80) {
        o[0] = c;
        return 1;
    }
    if (c < 0x800) {
        o[0] = 0xc0 | c >> 6;
        o[1] = 0x80 | (c & 63);
        return 2;
    }
    if (c < 0x10000) {
        o[0] = 0xe0 | c >> 12;
        o[1] = 0x80 | (c >> 6 & 63);
        o[2] = 0x80 | (c & 63);
        return 3;
    }
    o[0] = 0xf0 | c >> 18;
    o[1] = 0x80 | (c >> 12 & 63);
    o[2] = 0x80 | (c >> 6 & 63);
    o[3] = 0x80 | (c & 63);
    return 4;
}

static char *json_string(const char **p)
{
    if (**p != '"')
        return NULL;
    const char *s = ++*p;
    while (*s && *s != '"')
        s += *s == '\\' && s[1] ? 2 : 1;
    if (*s != '"')
        return NULL;
    char *out = malloc(s - *p + 1), *o = out;
    for (const char *c = *p; c < s; c++) {
        if (*c != '\\') {
            *o++ = *c;
            continue;
        }
        switch (*++c) {
        case 'n': *o++ = '\n'; break;
        case 't': *o++ = '\t'; break;
        case 'r': *o++ = '\r'; break;
        case 'b': *o++ = '\b'; break;
        case 'f': *o++ = '\f'; break;
        case 'u': {
            int v = s - c > 4 ? hex4(c + 1) : -1;
            if (v < 0)
                break;
            c += 4;
            if (v >= 0xd800 && v < 0xdc00 && s - c > 6 && c[1] == '\\' && c[2] == 'u') {
                int low = hex4(c + 3);
                if (low >= 0xdc00 && low < 0xe000) {
                    v = 0x10000 + ((v - 0xd800) << 10) + (low - 0xdc00);
                    c += 6;
                }
            }
            if (v >= 0xd800 && v < 0xe000)
                v = 0xfffd;
            o += utf8_put(o, v);
            break;
        }
        default: *o++ = *c;
        }
    }
    *o = 0;
    *p = s + 1;
    return out;
}

static J *json_value(const char **p, int depth)
{
    space(p);
    J *j = calloc(1, sizeof *j);
    char c = **p;
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        J **tail = &j->child;
        j->type = c;
        ++*p;
        space(p);
        while (**p != close) {
            char *key = NULL;
            if (c == '{') {
                space(p);
                key = json_string(p);
                space(p);
                if (!key || **p != ':') {
                    free(key);
                    goto bad;
                }
                ++*p;
            }
            J *v = depth < 16 ? json_value(p, depth + 1) : NULL;
            if (!v) {
                free(key);
                goto bad;
            }
            v->key = key;
            *tail = v;
            tail = &v->next;
            space(p);
            if (**p == ',')
                ++*p;
            else if (**p != close)
                goto bad;
        }
        ++*p;
    } else if (c == '"') {
        j->type = '"';
        if (!(j->str = json_string(p)))
            goto bad;
    } else if (!strncmp(*p, "true", 4)) {
        j->type = 't';
        j->num = 1;
        *p += 4;
    } else if (!strncmp(*p, "false", 5)) {
        j->type = 'f';
        *p += 5;
    } else if (!strncmp(*p, "null", 4)) {
        j->type = '0';
        *p += 4;
    } else {
        char *end;
        j->type = 'n';
        j->num = strtod(*p, &end);
        if (end == *p)
            goto bad;
        *p = end;
    }
    return j;
bad:
    json_free(j);
    return NULL;
}

static const J *get(const J *j, const char *key)
{
    for (const J *c = j->child; c; c = c->next)
        if (c->key && !strcmp(c->key, key))
            return c;
    return NULL;
}

static double num(const J *j, const char *key, double other)
{
    const J *v = get(j, key);
    return v && (v->type == 'n' || v->type == 't' || v->type == 'f') ? v->num : other;
}

static const char *str(const J *j, const char *key)
{
    const J *v = get(j, key);
    return v && v->type == '"' ? v->str : NULL;
}

// length of the UTF-8 letter at s (n bytes there): 0 incomplete, -1 wrong
static int utf8_len(const unsigned char *s, size_t n)
{
    int len = s[0] < 0x80 ? 1 : s[0] >= 0xc2 && s[0] < 0xe0 ? 2 :
              s[0] >= 0xe0 && s[0] < 0xf0 ? 3 : s[0] >= 0xf0 && s[0] < 0xf5 ? 4 : -1;
    for (int i = 1; i < len; i++) {
        if ((size_t)i >= n)
            return 0;
        if ((s[i] & 0xc0) != 0x80)
            return -1;
    }
    return len;
}

#include "form.h"

static void print_string(const char *s, size_t n)
{
    putchar('"');
    for (size_t i = 0; i < n;) {
        unsigned char c = s[i];
        if (c == '"' || c == '\\') {
            printf("\\%c", c);
            i++;
        } else if (c == '\n') {
            fputs("\\n", stdout);
            i++;
        } else if (c < 0x20) {
            printf("\\u%04x", c);
            i++;
        } else {
            int len = utf8_len((const unsigned char *)s + i, n - i);
            if (len <= 0) {
                fputs("\\ufffd", stdout);
                i++;
            } else {
                fwrite(s + i, 1, len, stdout);
                i += len;
            }
        }
    }
    putchar('"');
}

// ---- choosing a word ----
typedef struct {
    float temp, top_p;
    int top_k;
    uint64_t rng;
} Choice;

static float soft(float x, float cap) { return cap > 0 ? cap * tanhf(x / cap) : x; }   // 0: no cap

static double uniform(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}

// scores[n] -> place in the list
static int choose(const float *scores, int n, Choice *c, float cap)
{
    if (c->temp <= 0) {
        int best = 0;
        for (int i = 1; i < n; i++)
            if (scores[i] > scores[best])
                best = i;
        return best;
    }
    int k = c->top_k > 0 && c->top_k < MAX_TOPK ? c->top_k : MAX_TOPK, have = 0;
    int at[MAX_TOPK];
    float v[MAX_TOPK];                  // best first
    if (k > n)
        k = n;
    for (int i = 0; i < n; i++) {
        float x = scores[i];
        if (have == k && !(x > v[k - 1]))
            continue;
        int j = have < k ? have++ : k - 1;
        for (; j > 0 && v[j - 1] < x; j--) {
            v[j] = v[j - 1];
            at[j] = at[j - 1];
        }
        v[j] = x;
        at[j] = i;
    }
    double p[MAX_TOPK], sum = 0, max;
    for (int i = 0; i < have; i++)
        v[i] = soft(v[i], cap);
    max = v[0];
    for (int i = 0; i < have; i++)
        sum += p[i] = exp(v[i] - max);
    if (c->top_p < 1) {           // 0: the best word only
        double run = 0;
        for (int i = 0; i < have; i++) {
            run += p[i];
            if (run >= c->top_p * sum) {
                have = i + 1;
                break;
            }
        }
    }
    sum = 0;
    for (int i = 0; i < have; i++)
        sum += p[i] = exp((v[i] - max) / c->temp);
    double u = uniform(&c->rng) * sum;
    for (int i = 0; i < have; i++)
        if ((u -= p[i]) <= 0)
            return at[i];
    return at[have - 1];
}

// ---- how many guesses ----
// The helper says how sure it is of a guess. How often such a guess is right is
// learned here, in steps of a tenth. A guess is made, and checked, while it
// brings more words than the engine writes in the time it costs.
#define SURE 10
#define GROUP 4                     // words a matrix takes at once: within a group more cost little
typedef struct {
    double right[SURE], seen[SURE]; // guesses of that sureness, old ones count less
    double pass[MAX_GUESS + 2];     // seconds for a pass with n words, 0 unknown
    double guess;                   // seconds for one guess
    double words, time;             // recent words and their seconds: the speed
    double gain;                    // what asking the helper brought lately, in words a pass
    double hit;                     // chance that one guess is right, recent (for the log)
    double chance[MAX_GUESS];       // this pass: that this guess and all before it are right
    int step[MAX_GUESS];            // this pass: sureness of the guess
    unsigned turn;
} Guessing;

static void keep(double *mean, double v) { *mean = *mean ? 0.8 * *mean + 0.2 * v : v; }

static void guessing_init(Guessing *g)
{
    static const double usual[SURE] = { .05, .1, .15, .2, .25, .35, .4, .5, .6, .87 };
    memset(g, 0, sizeof *g);
    for (int i = 0; i < SURE; i++) {
        g->right[i] = 4 * usual[i];
        g->seen[i] = 4;
    }
    g->hit = 0.5;
}

// Seconds for a pass with n words. Not measured yet: from the nearest number
// that is. Never more than for a pass with more words.
static double pass_time(const Guessing *g, int n)
{
    static const double growth[MAX_GUESS + 2] = { 0, 1, 1.05, 1.1, 1.15, 2 };
    double t = g->pass[n];
    for (int d = 1; !t && d <= MAX_GUESS; d++)
        for (int m = n - d; m <= n + d; m += 2 * d)
            if (!t && m >= 1 && m <= MAX_GUESS + 1 && g->pass[m])
                t = g->pass[m] * growth[n] / growth[m];
    for (int m = n + 1; m <= MAX_GUESS + 1; m++)
        if (g->pass[m] && g->pass[m] < t)
            t = g->pass[m];
    return t ? t : growth[n];
}

static double guess_time(const Guessing *g) { return g->guess ? g->guess : 0.05 * pass_time(g, 1); }
static double speed(const Guessing *g) { return g->time ? g->words / g->time : 1 / pass_time(g, 1); }

// The most guesses to ask for in this pass, 0: do not ask the helper.
static int how_many(Guessing *g, int most)
{
    g->turn++;
    if (g->turn % 61 == 0)
        return 0;                   // keep watching the time of a single word
    return g->gain < 0 && g->turn % 8 ? 0 : most;
}

// After guess i: is one more worth its time?
static int one_more(void *arg, int i, float sure)
{
    Guessing *g = arg;
    int step = (int)(sure * SURE);
    g->step[i] = step < 0 ? 0 : step >= SURE ? SURE - 1 : step;
    g->chance[i] = (i ? g->chance[i - 1] : 1) * g->right[g->step[i]] / g->seen[g->step[i]];
    if (i + 1 == MAX_GUESS)
        return 0;
    double more = pass_time(g, i + 3) - pass_time(g, i + 2);
    return 0.9 * g->chance[i] > speed(g) * (guess_time(g) + (more > 0 ? more : 0));
}

// How many of the guesses made are checked.
static int worth(Guessing *g, int made)
{
    double words = 1, now = speed(g), none = 1 - now * pass_time(g, 1), best = none;
    int k = 0;
    for (int i = 0; i < made; i++) {
        words += g->chance[i];
        double left = words - now * pass_time(g, i + 2);
        if (left > best) {
            best = left;
            k = i + 1;
        }
    }
    g->gain = 0.9 * g->gain + 0.1 * (best - none - now * made * guess_time(g));
    if (g->turn % 61 == 30 && made < GROUP)
        k = made;                   // and the time of more words
    return k;
}

static void learn(Guessing *g, int i, int hit)
{
    int s = g->step[i];
    g->right[s] = 0.98 * g->right[s] + hit;
    g->seen[s] = 0.98 * g->seen[s] + 1;
}

// ---- input lines ----
// Read without blocking while an answer is written, so that "stop" is seen.
typedef struct Line {
    J *q;                       // NULL: not JSON
    char id[128];               // as JSON
    int cancelled;
    struct Line *next;
} Line;

static struct {
    char *buf;
    size_t len, cap;
    int eof;
    Line *first, **last;
} in = { .last = &in.first };

static void id_of(const J *q, char *out, size_t max)    // the id goes back as it came
{
    const J *id = q ? get(q, "id") : NULL;
    snprintf(out, max, "null");
    if (id && id->type == 'n')
        snprintf(out, max, "%.17g", id->num);
    else if (id && id->type == '"' && strlen(id->str) < 100 && !strpbrk(id->str, "\"\\\n\r\t"))
        snprintf(out, max, "\"%s\"", id->str);
}

static Model *served;               // for commands that act while an answer is written
static int warming;                 // experts are read in the background: tell when done

// "experts":{"ram":n}, nothing for a model without
static void print_ram(void)
{
    int ram = model_experts_ram(served);
    if (ram >= 0)
        printf(",\"experts\":{\"ram\":%d}", ram);
}

// {"cmd":"room","mb":N}: memory for experts, 10^6 bytes
static void room(const J *q, const char *id)
{
    double mb = num(q, "mb", -1);
    int ok = model_marks(served) && mb >= 0 && mb < 1e9;
    if (ok) {
        model_room(served, (long)mb);
        warming = 1;
    }
    printf("{\"id\":%s,\"cmd\":\"room\",\"ok\":%s", id, ok ? "true" : "false");
    print_ram();
    puts("}");
    fflush(stdout);
}

static void take_line(const char *text, const char *running, int *stop)
{
    const char *p = text;
    space(&p);
    if (!*p)
        return;
    Line *l = calloc(1, sizeof *l);
    l->q = json_value(&p, 0);
    id_of(l->q, l->id, sizeof l->id);
    const char *cmd = l->q && l->q->type == '{' ? str(l->q, "cmd") : NULL;
    if (cmd && !strcmp(cmd, "room")) {      // acts at once, also before a waiting request
        room(l->q, l->id);
        json_free(l->q);
        free(l);
        return;
    }
    if (cmd && !strcmp(cmd, "stop")) {      // no answer of its own
        if (running && !strcmp(l->id, running))
            *stop = 1;
        for (Line *w = in.first; w; w = w->next)
            if (w->q && !get(w->q, "cmd") && !strcmp(w->id, l->id))
                w->cancelled = 1;
        json_free(l->q);
        free(l);
        return;
    }
    *in.last = l;
    in.last = &l->next;
}

// read what is there (wait: at least one read)
static void pump(int wait, const char *running, int *stop)
{
    while (!in.eof) {
        struct pollfd fd = { 0, POLLIN, 0 };
        int r = poll(&fd, 1, wait ? -1 : 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR)
                continue;
            return;
        }
        if (in.cap - in.len < 65536) {
            in.cap = 2 * in.cap + 131072;
            in.buf = realloc(in.buf, in.cap);
        }
        ssize_t got = read(0, in.buf + in.len, in.cap - in.len - 1);
        if (got <= 0) {
            if (got < 0 && errno == EINTR)
                continue;
            in.eof = 1;
            if (in.len) {
                in.buf[in.len] = 0;
                take_line(in.buf, running, stop);
                in.len = 0;
            }
            return;
        }
        size_t from = 0, at = in.len;
        in.len += got;
        for (; at < in.len; at++)
            if (in.buf[at] == '\n') {
                in.buf[at] = 0;
                take_line(in.buf + from, running, stop);
                from = at + 1;
            }
        memmove(in.buf, in.buf + from, in.len - from);
        in.len -= from;
        wait = 0;
    }
}

// ---- one request ----
#define TUNE 8                      // passes timed per thread count
#define TUNE_EVERY 512

typedef struct {
    Model *m;
    Ctx *chat[2];                   // two, so that a short request does not lose a long chat
    Ctx *c;                         // the chat of the last request or load
    int context, most, full;
    Guessing g;
    Words w;                        // candidates for one word
    uint8_t *allow;
    int *list;
    float *exact;
    Lexicon *lex;                   // made for the first forced form
    int cap, tune_at;               // cap: chosen by measuring, for RAM jobs
    double tune_gbs[3][TUNE];       // measured with 2, 3 and 4 threads
    int try_cap, try_read;          // fixed most threads, 0: chosen here
    int try_guess;                  // fixed number of guesses, -1: chosen here
    int debug;
    const char *id;                 // as JSON
    int save_at;                    // words of e->c that "save" writes, -1: all of them
    int end[8], n_end;              // the words that end an answer
} Engine;

// How many threads for the jobs of writing that wait for the RAM (Engine.cap).
// Only those jobs are timed. At the start, and again every 512 writing passes,
// 2, 3 and 4 take turns; then the one with the most bytes per second stays.
static int cap_now(const Engine *e)
{
    int at = e->tune_at % TUNE_EVERY, cap = at < 3 * TUNE ? 2 + at % 3 : e->cap;
    return cap < pool_size() ? cap : pool_size();
}

// the limits of the next writing pass
static void writing_caps(const Engine *e)
{
    if (e->try_cap)
        model_caps(e->m, e->try_cap, e->try_cap);
    else
        model_caps(e->m, 0, cap_now(e));
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

// after a writing pass
static void tune(Engine *e)
{
    double sec, bytes;
    model_ram_work(e->m, &sec, &bytes);
    if (!e->try_cap && sec > 0) {
        int at = e->tune_at++ % TUNE_EVERY;
        if (at < 3 * TUNE)
            e->tune_gbs[at % 3][at / 3] = bytes / sec;
        if (at == 3 * TUNE - 1) {
            double best = 0;
            for (int i = 0; i < 3; i++) {
                double v[TUNE];
                memcpy(v, e->tune_gbs[i], sizeof v);
                qsort(v, TUNE, sizeof *v, by_value);
                if (v[TUNE / 2] > best) {       // the middle one: a stray pass does not count
                    best = v[TUNE / 2];
                    e->cap = 2 + i;
                }
            }
        }
    }
    writing_caps(e);
}

// "try": settings to measure with, from this request on. All or nothing.
static const char *try_read(Engine *e, const J *t)
{
    static const struct { const char *name; int lo, hi; } known[] = {
        { "cap", 0, 4 }, { "read_cap", 0, 4 }, { "tile_kb", 16, 512 }, { "prefetch", 0, 4096 },
        { "guess", -1, MAX_GUESS }, { "debug", 0, 1 }, { "exact", 0, 1 },
        { "loaders", 1, 4 } };
    enum { N = sizeof known / sizeof *known };
    static char bad[120];
    int value[N] = { 0 }, set[N] = { 0 };
    if (t->type != '{')
        return "try must be an object";
    for (const J *v = t->child; v; v = v->next) {
        int i = 0;
        while (i < N && strcmp(v->key, known[i].name))
            i++;
        if (i == N)
            return "try knows cap, read_cap, tile_kb, prefetch, guess, debug, exact and loaders";
        if (v->type != 'n' || !(v->num >= known[i].lo && v->num <= known[i].hi) ||
            v->num != (int)v->num) {
            snprintf(bad, sizeof bad, "try: %s must be a whole number from %d to %d", known[i].name,
                     known[i].lo, known[i].hi);
            return bad;
        }
        value[i] = (int)v->num;
        set[i] = 1;
    }
    if (model_marks(e->m) && set[3])
        return "try: prefetch does nothing with this model";
    if (set[0])
        e->try_cap = value[0];
    if (set[1])
        e->try_read = value[1];
    if (set[2])
        model_tile(e->m, value[2]);
    if (set[3])
        model_prefetch(e->m, value[3]);
    if (set[4])
        e->try_guess = value[4];
    if (set[5]) {
        e->debug = value[5];
        model_debug(e->m, e->debug);
    }
    if (set[6])
        model_att_floats(e->m, value[6]);
    if (set[7])
        model_loaders(e->m, value[7]);
    return NULL;
}

static const char *const part_name[PARTS] = { "matrix", "attention", "sketch", "exact", "helper",
                                             "words" };

static void print_parts(const char *name, const double *sec, double total)
{
    double rest = total;
    printf("\"%s\":{", name);
    for (int i = 0; i < PARTS; i++) {
        printf("\"%s\":%.1f,", part_name[i], 1e3 * sec[i]);
        rest -= sec[i];
    }
    printf("\"rest\":%.1f}", rest > 0 ? 1e3 * rest : 0.0);
}

static void print_ms(const double *sec)
{
    for (int i = 0; i < PARTS; i++)
        printf("%s\"%s\":%.1f", i ? "," : "", part_name[i], 1e3 * sec[i]);
}

// ---- the debug log ----
// Numbers only, no text of the chat: extra lines before the "done" line, each
// short, {"id":..,"debug":"kind","v":{..}}.
typedef struct {
    double *ms[2];                  // time of every pass: reading, writing
    int n[2], cap[2];
    double guess_ms[MAX_GUESS + 1];
    int guess_passes[MAX_GUESS + 1], guess_right[MAX_GUESS + 1];
    struct rusage use;
    PoolCounts pool;
} Debug;

static void debug_start(Engine *e, Debug *d)
{
    ModelStats s;
    model_stats(e->m, &s);          // from zero
    pool_counts(&d->pool);
    getrusage(RUSAGE_SELF, &d->use);
}

static void pass_add(Debug *d, int writing, double sec, int guesses, int right)
{
    if (d->n[writing] == d->cap[writing]) {
        d->cap[writing] = 2 * d->cap[writing] + 64;
        d->ms[writing] = realloc(d->ms[writing], d->cap[writing] * sizeof(double));
    }
    d->ms[writing][d->n[writing]++] = 1e3 * sec;
    if (writing) {
        d->guess_ms[guesses] += 1e3 * sec;
        d->guess_passes[guesses]++;
        d->guess_right[guesses] += right;
    }
}

static void begin(const Engine *e, const char *kind)
{
    printf("{\"id\":%s,\"debug\":\"%s\",\"v\":{", e->id, kind);
}

static void list_long(const char *name, const long *v, int n)
{
    printf("\"%s\":[", name);
    for (int i = 0; i < n; i++)
        printf("%s%ld", i ? "," : "", v[i]);
    printf("]");
}

static void debug_parts(const Engine *e, const char *phase, const double *sec, double total)
{
    double rest = total;
    for (int i = 0; i < PARTS; i++)
        rest -= sec[i];
    begin(e, "parts");
    printf("\"phase\":\"%s\",", phase);
    print_ms(sec);
    printf(",\"rest\":%.1f}}\n", rest > 0 ? 1e3 * rest : 0.0);
}

static void print_experts(const ExpertStats *x)
{
    printf(",\"experts\":{\"ram\":%d,\"loads\":%ld,\"mb\":%.1f,\"wait_s\":%.3f}", x->ram, x->loads,
           x->mb, x->wait_s);
}

// xp: what the experts did while reading and writing, NULL: none
static void debug_print(Engine *e, Debug *d, const double *parts_read, const double *parts_write,
                        double read_s, double write_s, const ExpertStats *xp)
{
    static const char *const phase[2] = { "read", "write" };
    ModelStats s;
    model_stats(e->m, &s);
    double mean[2] = { 0, 0 };
    for (int w = 0; w < 2; w++) {
        int n = d->n[w];
        if (!n)
            continue;
        for (int i = 0; i < n; i++)
            mean[w] += d->ms[w][i] / n;
        qsort(d->ms[w], n, sizeof(double), by_value);
        begin(e, "pass");
        printf("\"phase\":\"%s\",\"n\":%d,\"min\":%.1f,\"median\":%.1f,\"p90\":%.1f,\"max\":%.1f",
               phase[w], n, d->ms[w][0], d->ms[w][n / 2], d->ms[w][(n - 1) * 9 / 10], d->ms[w][n - 1]);
        if (xp)
            print_experts(&xp[w]);
        printf("}}\n");
    }
    for (int g = 0; g <= MAX_GUESS; g++)
        if (d->guess_passes[g]) {
            begin(e, "pass");
            printf("\"guesses\":%d,\"passes\":%d,\"mean_ms\":%.1f,\"right\":%d}}\n", g,
                   d->guess_passes[g], d->guess_ms[g] / d->guess_passes[g], d->guess_right[g]);
        }
    // mean per pass and layer; "rest": the pass outside the layers
    int layers = model_layers(e->m);
    for (int w = 0; w < 2; w++) {
        if (!d->n[w])
            continue;
        double sum = 0;
        for (int l = 0; l < layers; l++)
            sum += 1e3 * s.layer_s[w][l] / d->n[w];
        for (int from = 0; from < layers; from += 12) {
            begin(e, "layers");
            printf("\"phase\":\"%s\",\"from\":%d,", phase[w], from);
            if (!from)
                printf("\"pass_ms\":%.1f,\"rest_ms\":%.1f,", mean[w], mean[w] - sum);
            printf("\"ms\":[");
            for (int l = from; l < layers && l < from + 12; l++)
                printf("%s%.1f", l > from ? "," : "", 1e3 * s.layer_s[w][l] / d->n[w]);
            printf("]}}\n");
        }
    }
    debug_parts(e, "read", parts_read, read_s);
    debug_parts(e, "write", parts_write, write_s);
    double matrix_s = parts_read[PART_MATRIX] + parts_write[PART_MATRIX];
    const double bytes[3] = { s.matrix_bytes, s.helper_bytes, s.sketch_bytes };
    const double sec[3] = { matrix_s, s.helper_matrix_s, s.sketch_s };
    static const char *const what[3] = { "matrix", "helper_matrix", "sketch" };
    for (int i = 0; i < 3; i++) {
        begin(e, "parts");
        printf("\"what\":\"%s\",\"gb\":%.3f,\"gb_s\":%.2f}}\n", what[i], bytes[i] / 1e9,
               sec[i] > 0 ? bytes[i] / 1e9 / sec[i] : 0.0);
    }

    PoolCounts now_counts;
    pool_counts(&now_counts);
    int threads = pool_size() < 8 ? pool_size() : 8;
    double busy = 0;
    for (int i = 0; i < pool_size(); i++)
        busy += s.busy[i];
    long late[8], sleeps[8];
    for (int i = 0; i < threads; i++) {
        late[i] = now_counts.late[i] - d->pool.late[i];
        sleeps[i] = now_counts.sleeps[i] - d->pool.sleeps[i];
    }
    begin(e, "threads");
    printf("\"jobs\":%ld,\"share\":[", s.jobs);
    for (int i = 0; i < threads; i++)
        printf("%s%.1f", i ? "," : "", busy > 0 ? 100 * s.busy[i] / busy : 0.0);
    printf("],\"busy_ms\":%.0f}}\n", 1e3 * busy);
    begin(e, "threads");
    list_long("late", late, threads);
    printf(",");
    list_long("sleeps", sleeps, threads);
    printf(",\"wakes\":%ld,\"waits\":%ld,\"wait_ms\":%.1f}}\n", now_counts.wakes - d->pool.wakes,
           now_counts.waits - d->pool.waits, 1e-6 * (now_counts.wait_ns - d->pool.wait_ns));

    begin(e, "tune");
    printf("\"cap_gb_s\":[");
    for (int i = 0; i < 3; i++) {
        double v[TUNE];
        memcpy(v, e->tune_gbs[i], sizeof v);
        qsort(v, TUNE, sizeof *v, by_value);
        printf("%s%.2f", i ? "," : "", v[TUNE / 2] / 1e9);
    }
    printf("],\"cap\":%d,\"fixed_cap\":%d,\"read_cap\":%d,\"tile_kb\":%ld,\"prefetch\":%ld,"
           "\"batch\":%d}}\n", e->cap, e->try_cap, e->try_read, model_tile_kb(e->m),
           model_look_ahead(e->m), model_batch(e->m));
    begin(e, "tune");
    printf("\"guess_fixed\":%d,\"hit\":%.2f,\"guess_ms\":%.1f,\"pass_ms_by_words\":[", e->try_guess,
           e->g.hit, 1e3 * e->g.guess);
    for (int i = 1; i <= MAX_GUESS + 1; i++)
        printf("%s%.1f", i > 1 ? "," : "", 1e3 * e->g.pass[i]);
    printf("]}}\n");

    struct rusage use;
    getrusage(RUSAGE_SELF, &use);
    begin(e, "memory");
    printf("\"ctx\":%d,\"kv_bytes\":%ld,\"pread_bytes\":%ld,\"majflt\":%ld,\"minflt\":%ld,"
           "\"nvcsw\":%ld,\"nivcsw\":%ld}}\n", ctx_len(e->c),
           ctx_bytes(e->chat[0]) + ctx_bytes(e->chat[1]), s.pread_bytes,
           use.ru_majflt - d->use.ru_majflt, use.ru_minflt - d->use.ru_minflt,
           use.ru_nvcsw - d->use.ru_nvcsw, use.ru_nivcsw - d->use.ru_nivcsw);
}

typedef struct {
    char *text;
    size_t len, sent, cap;
    size_t from;                    // no stop text begins before: thoughts end here
    char **stop;
    int nstop, stopped;
    int begun;                      // the answer has a letter
} Text;

static void line(const Engine *e, int token, const char *s, size_t n)
{
    printf("{\"id\":%s,\"token\":%d,\"text\":", e->id, token);
    print_string(s, n);
    puts("}");
    fflush(stdout);
}

// Add a piece of text; answer: 0 for a thought or its marks, which stop texts
// do not count in. Returns how much of t->text may be sent now (from t->sent):
// not what can still be part of a stop text, and only whole letters.
static size_t text_add(Text *t, const char *piece, int n, int answer, int last)
{
    if (t->len + n + 1 > t->cap) {
        t->cap = 2 * (t->len + n) + 256;
        t->text = realloc(t->text, t->cap);
    }
    memcpy(t->text + t->len, piece, n);
    t->len += n;
    t->text[t->len] = 0;
    if (!answer)
        t->from = t->len;
    for (int i = 0; i < n && answer && !t->begun; i++)
        t->begun = !strchr(" \n\r\t", piece[i]);
    size_t at = t->sent > t->from ? t->sent : t->from, end = t->len, hold = 0;
    for (int i = 0; i < t->nstop; i++) {
        size_t s = strlen(t->stop[i]);
        if (!s)
            continue;
        char *found = memmem(t->text + at, t->len - at, t->stop[i], s);
        if (found && (size_t)(found - t->text) < end) {
            end = found - t->text;
            t->stopped = 1;
        }
        for (size_t p = s - 1 < t->len - at ? s - 1 : t->len - at; p > hold; p--)
            if (!memcmp(t->text + t->len - p, t->stop[i], p)) {
                hold = p;
                break;
            }
    }
    if (!t->stopped) {
        end = t->len - hold;
        // only whole letters
        size_t i = t->sent;
        while (i < end) {
            int l = utf8_len((unsigned char *)t->text + i, end - i);
            if (l == 0 && !last)
                break;
            i += l > 0 && i + l <= end ? (size_t)l : 1;
        }
        end = i;
    }
    return end - t->sent;
}

// add one word; print what can be sent
static void say(Engine *e, Text *t, int word, int answer, int last)
{
    char piece[TOK_PIECE_MAX];
    int n = model_tok(e->m) ? tok_decode(model_tok(e->m), word, piece) : 0;
    size_t send = text_add(t, piece, n, answer, last);
    line(e, word, t->text + t->sent, send);
    t->sent += send;
}

static void error(const Engine *e, const char *what)
{
    printf("{\"id\":%s,\"error\":\"%s\"}\n", e->id, what);
    fflush(stdout);
}

static void first_logprobs(const Engine *e, const Words *ws, const J *want, FILE *f)
{
    float cap = model_softcap(e->m);
    double max = -1e30, sum = 0;
    for (int i = 0; i < ws->n; i++)
        max = soft(ws->score[i], cap) > max ? soft(ws->score[i], cap) : max;
    for (int i = 0; i < ws->n; i++)
        sum += exp(soft(ws->score[i], cap) - max);
    fprintf(f, ",\"first_logprobs\":[");
    for (const J *w = want->child; w; w = w->next) {
        double v = -999;
        for (int i = 0; i < ws->n; i++)
            if (ws->id[i] == (int)w->num) {
                v = soft(ws->score[i], cap) - max - log(sum);
                break;
            }
        fprintf(f, "%s%.5f", w == want->child ? "" : ",", v);
    }
    fprintf(f, "]");
}

typedef struct {
    Engine *e;
    Choice ch;
    Text out;
    Form form;
    int forced_on, max, count, forced_n, done, stop;
    // thoughts: the model writes them between two control words, before the answer
    int think_open, think_close, thinking, think_n;
    int late_marks_text;        // a thought stands only before the answer
} Answer;

#define THINK_OPEN "<|channel>"
#define THINK_CLOSE "<channel|>"

static int is_end(const Tok *tok, int word)
{
    return tok ? tok_is_end(tok, word) : word == 1 || word == 106;
}

// the word after output state t of the pass; -1: nothing fits
static int pick(Answer *a, int t)
{
    Engine *e = a->e;
    float cap = model_softcap(e->m);
    if (a->forced_on) {
        int n = form_allowed(&a->form, e->lex, e->allow, model_vocab(e->m), e->list);
        if (form_complete(&a->form))
            for (int i = 0; i < e->n_end; i++) {
                e->allow[e->end[i]] = 1;
                e->list[n++] = e->end[i];
            }
        if (!n || form_over)
            return -1;
        if (n <= F_FEW) {           // few words: score just these
            int k = 0;
            for (int i = 0; k < n && i < model_vocab(e->m); i++)
                if (e->allow[i])
                    e->list[k++] = i;
            model_exact(e->m, t, e->list, k, e->exact);
            return e->list[choose(e->exact, k, &a->ch, cap)];
        }
        model_pick(e->m, t, e->allow, &e->w);
    } else {
        model_pick(e->m, t, NULL, &e->w);
    }
    return e->w.n ? e->w.id[choose(e->w.score, e->w.n, &a->ch, cap)] : -1;
}

// Follows the thoughts; 1: the word belongs to one (or is its mark).
static int in_thought(Answer *a, int word)
{
    int was = a->thinking;
    if (word == a->think_open && !(a->late_marks_text && a->out.begun))
        a->thinking = 1;
    else if (word == a->think_close)
        a->thinking = 0;
    return was || a->thinking;
}

// send one word of the answer and follow the form; sets done at the end
static void emit(Answer *a, int word)
{
    Engine *e = a->e;
    const Tok *tok = model_tok(e->m);
    if (word < 0 || is_end(tok, word)) {
        a->done = 1;
        return;
    }
    if (a->forced_on) {
        char piece[TOK_PIECE_MAX];
        int n = tok_decode(tok, word, piece);
        if (!form_word(&a->form, piece, n, word < e->lex->vocab && e->lex->mark[word]) || form_over) {
            a->done = 1;
            return;
        }
    }
    a->count++;
    a->think_n += a->thinking;
    int thought = in_thought(a, word);
    say(e, &a->out, word, !thought, a->count >= a->max);
    if (a->out.stopped || a->count >= a->max)
        a->done = 1;
    if (a->forced_on && form_complete(&a->form)) {
        int more = 0;
        for (int i = 0; i < a->form.now.n; i++)
            more |= a->form.now.s[i].part < a->form.tpl[a->form.now.s[i].tpl].n;
        if (!more)
            a->done = 1;            // nothing else may follow
    }
}

// words the form dictates: send them, they go into the next pass unasked
static int forced(Answer *a, int *words, int max)
{
    if (!a->forced_on || a->done)
        return 0;
    int n = form_forced(&a->form, model_tok(a->e->m), words, max), k = 0;
    for (; k < n && !a->done; k++) {
        int before = a->count;
        emit(a, words[k]);
        if (a->count == before)
            break;                  // it does not fit after all
        a->forced_n++;
    }
    return k;
}

// ---- the two chats ----
// the number of a control word, -1 without one
static int control(const Engine *e, const char *text)
{
    int word[2];
    return model_tok(e->m) && tok_encode(model_tok(e->m), text, 1, word, 2) == 1 ? word[0] : -1;
}

// the words of a text, as a request reads them
static int encode(const Engine *e, const char *text, int **words)
{
    int n = tok_encode(model_tok(e->m), text, 1, NULL, 0);
    *words = malloc((size_t)(n > 0 ? n : 1) * sizeof **words);
    return tok_encode(model_tok(e->m), text, 1, *words, n);
}

// words in common with a chat; at least one of the n words is always read
static int common_with(const Ctx *c, const int *words, int n)
{
    int same = 0;
    while (same < ctx_len(c) && same < n - 1 && ctx_words(c)[same] == words[same])
        same++;
    return same;
}

// The chat with the longer beginning it can go back to (of two equal ones the
// shorter chat: less is lost). *reuse and *common are that chat's.
static Ctx *longer_beginning(const Engine *e, const int *words, int n, int *reuse, int *common)
{
    int same[2], can[2];
    for (int i = 0; i < 2; i++) {
        same[i] = common_with(e->chat[i], words, n);
        can[i] = ctx_keeps(e->chat[i], same[i]);
    }
    int i = can[1] > can[0];
    if (can[0] == can[1])
        i = can[0] ? ctx_len(e->chat[1]) < ctx_len(e->chat[0]) : same[1] > same[0];
    *reuse = can[i];
    *common = same[i];
    return e->chat[i];
}

// the empty chat, or else the one that is read again soonest
static Ctx *shorter_chat(const Engine *e)
{
    return e->chat[ctx_len(e->chat[1]) < ctx_len(e->chat[0])];
}

// Chat c is going to hold `words`: the other one goes if both would take more
// memory than the chosen context (and a little) allows.
static void make_room(const Engine *e, const Ctx *c, int words)
{
    Ctx *other = e->chat[c == e->chat[0]];
    int mine = ctx_top(c) > words ? ctx_top(c) : words;
    if (ctx_top(other) && ctx_top(other) + mine > e->context + SPARE)
        ctx_drop(other);
}

// ---- a model with experts ----
// Its chats go back only to marks, and hold the hidden state at each of them.

// words of the beginning if the first `bytes` of the text are whole words of the
// whole text, too, else 0
static int mark_word(const Engine *e, const char *text, double bytes, const int *words, int n)
{
    if (!(bytes >= 1 && bytes <= (double)strlen(text)))
        return 0;
    size_t len = (size_t)bytes;
    char *head = strndup(text, len);
    int *part = NULL, k = encode(e, head, &part);
    int good = k > 0 && k <= n && !memcmp(part, words, (size_t)k * sizeof *part);
    free(head);
    free(part);
    return good ? k : 0;
}

// The chat that has all n words and the state after them (the last used one
// first), NULL: none. h (or NULL) gets that state.
static Ctx *holds_all(const Engine *e, const int *words, int n, float *h)
{
    if (!model_marks(e->m))
        return NULL;
    for (int i = 0; i < 2; i++) {
        Ctx *c = i ? e->chat[e->c == e->chat[0]] : e->c;
        if (ctx_len(c) >= n && !memcmp(ctx_words(c), words, (size_t)n * sizeof *words) &&
            ctx_keeps(c, n) == n && ctx_last(c, n, h))
            return c;
    }
    return NULL;
}

// a turn ends somewhere in words[from..to)
static int turn_ended(const Engine *e, const int *words, int from, int to)
{
    for (int i = from; i < to; i++)
        if (is_end(model_tok(e->m), words[i]))
            return 1;
    return 0;
}

// Another conversation with the same beginning: the last used chat is not cut
// back to it, the beginning goes into the other one. It is another one if the
// common part ends within the beginning; without marks, if it has the whole
// beginning and no turn ends after it.
static Ctx *keep_conversation(const Engine *e, Ctx *c, const int *words, int reuse)
{
    int begin = ctx_begin(c);
    if (c != e->c || !reuse || !begin || ctx_len(c) <= reuse + USEFUL)
        return c;
    if (model_marks(e->m) ? reuse > begin :
        reuse < USEFUL || reuse < begin || turn_ended(e, words, begin, reuse))
        return c;
    Ctx *other = e->chat[c == e->chat[0]];
    return ctx_copy(c, other, reuse) ? other : c;
}

// Without marks, for a request that only reads: a chat that has all n words and
// can read the last of them again, the last used one first. NULL: none.
static Ctx *reads_again(const Engine *e, const int *words, int n)
{
    for (int i = 0; i < 2 && n > 1; i++) {
        Ctx *c = i ? e->chat[e->c == e->chat[0]] : e->c;
        if (ctx_len(c) >= n && !memcmp(ctx_words(c), words, (size_t)n * sizeof *words) &&
            ctx_keeps(c, n - 1) == n - 1)
            return c;
    }
    return NULL;
}

// ---- one request ----
typedef struct {
    Answer a;                       // what is written, and how words are chosen
    const J *q;
    int *words, n;                  // the prompt
    int begin;                      // words of system text and tools, 0: not said
    int held;                       // words the chat holds again once read, 0: none
    int cached;                     // words not read
    int most, full, fixed;          // guesses, output list; fixed: for tests
    Ctx *c;                         // the chat
    double read_s, write_s, parts_read[PARTS], parts_write[PARTS];
    int passes, draft_n, draft_ok;
    char *extra;                    // "first_logprobs"
    size_t extra_len;
    Debug dbg;
} Request;

// the hidden states of a pass, the one that chose the last word, and the words
// that go into the next pass
static float h[BATCH * 4096], prev[4096];
static int pending[4096], batch[4096 + MAX_GUESS];

// The words of the request, and its "try"; NULL or what is wrong.
static const char *prompt_read(Engine *e, Request *r)
{
    const J *try = get(r->q, "try");
    if (try) {
        const char *bad = try_read(e, try);
        if (bad)
            return bad;
    }
    const J *tokens = get(r->q, "tokens");
    const char *text = str(r->q, "text");
    int n = 0;
    if (tokens && tokens->type == '[') {
        for (const J *t = tokens->child; t; t = t->next)
            n++;
        r->words = malloc((size_t)(n + 1) * sizeof *r->words);
        n = 0;
        for (const J *t = tokens->child; t; t = t->next) {
            if (t->type != 'n' || !(t->num >= 0 && t->num < model_vocab(e->m)))
                return "a word number is not valid";
            r->words[n++] = (int)t->num;
        }
    } else if (text && model_tok(e->m)) {
        n = encode(e, text, &r->words);
    }
    r->n = n;
    if (n <= 0)
        return "no words to read";
    if (n >= e->context)
        return "too many words for the context";
    // where system text and tools end; only a text says it
    if (text && !tokens)
        r->begin = mark_word(e, text, num(r->q, "mark", 0), r->words, n);
    return NULL;
}

// The marks of thoughts, and whether the prompt ends inside one.
static void thoughts_read(Engine *e, Request *r)
{
    Answer *a = &r->a;
    a->think_open = control(e, THINK_OPEN);
    a->think_close = control(e, THINK_CLOSE);
    if (a->think_open < 0) {            // the other way of writing them
        a->think_open = control(e, "<think>");
        a->think_close = control(e, "</think>");
        a->late_marks_text = 1;         // its prompt opens the thought, before the answer
    }
    for (int i = r->n - 1; i >= 0 && a->think_open >= 0 && r->words[i] != a->think_close; i--)
        if (r->words[i] == a->think_open) {
            a->thinking = 1;
            break;
        }
}

static void stops_read(Text *out, const J *q)
{
    const J *stop = get(q, "stop");
    if (!stop)
        return;
    const J *s = stop->type == '[' ? stop->child : stop;
    for (; s; s = stop->type == '[' ? s->next : NULL)
        if (s->type == '"') {
            out->stop = realloc(out->stop, (out->nstop + 1) * sizeof *out->stop);
            out->stop[out->nstop++] = s->str;
        }
}

// How the answer is to be written; NULL or what is wrong.
static const char *answer_read(Engine *e, Request *r)
{
    Model *m = e->m;
    const J *q = r->q;
    Answer *a = &r->a;
    const J *choices = get(q, "choices");
    if (choices && choices->type != '0') {
        const char *bad = model_tok(m) ? form_read(&a->form, choices) : "no tokenizer for choices";
        if (bad)
            return bad;
        a->forced_on = 1;
        if (!e->lex)
            e->lex = lex_build(model_tok(m));
    }
    thoughts_read(e, r);
    double max_d = num(q, "max", 200);
    int room = e->context - r->n;
    a->max = max_d < 1 ? 1 : max_d > room ? room : (int)max_d;
    if (max_d == 0 && model_marks(m))
        a->max = 0;                     // only read
    int most = (int)num(q, "draft", e->most);
    r->most = most < 0 ? 0 : most > MAX_GUESS ? MAX_GUESS : most;
    r->full = num(q, "full", e->full) != 0;
    r->fixed = num(q, "draft_fixed", 0) != 0;       // for tests: always that many guesses
    a->ch = (Choice){ num(q, "temp", 0), num(q, "top_p", 0.95), (int)num(q, "top_k", 64),
                      (uint64_t)num(q, "seed", now() * 1e6) };
    stops_read(&a->out, q);
    return NULL;
}

// The chat the prompt is read in, and how much of it is there already.
static void chat_for(Engine *e, Request *r)
{
    int *words = r->words, n = r->n;
    Ctx *c = holds_all(e, words, n, h);
    Ctx *again = !model_marks(e->m) && r->a.max <= 1 ? reads_again(e, words, n) : NULL;
    if (c) {                        // nothing to read
        if (r->a.max > 1 && ctx_len(c) > n) {       // it is written on from there
            c = keep_conversation(e, c, words, n);
            ctx_rewind(c, n);
        }                           // else the chat stays as it is
        r->cached = n;
        e->c = c;
    } else if (again) {             // nothing is cut: the same words give the same values
        c = e->c = again;
        r->held = ctx_len(c);
        r->cached = ctx_rewind(c, n - 1);
    } else {
        int reuse, common;
        c = longer_beginning(e, words, n, &reuse, &common);
        if (reuse < USEFUL)
            c = shorter_chat(e);
        c = keep_conversation(e, c, words, reuse);
        e->c = c;
        r->cached = ctx_rewind(c, common_with(c, words, n));
        if (!r->cached)
            ctx_drop(c);            // nothing to keep: no memory of an older, longer chat
        make_room(e, c, n);         // for the answer: when it is written, most are short
    }
    r->c = c;
    ctx_keep_marks(c, 2);
    ctx_keep_marks(e->chat[c == e->chat[0]], 1);
    if (r->begin && r->cached >= r->begin)
        ctx_mark_begin(c, r->begin);
}

typedef struct {
    const Engine *e;
    int *stop;
    int done, n;                    // words of the prompt read, and all
    double said;                    // when it was last said how far the reading is
} Watch;

static void progress(Watch *w)
{
    double t = now();
    if (*w->stop || w->done >= w->n || t - w->said < PROGRESS_S)
        return;
    w->said = t;
    printf("{\"id\":%s,\"read\":%d,\"of\":%d}\n", w->e->id, w->done, w->n);
    fflush(stdout);
}

// asked between the steps of a long pass
static int told_to_stop(void *arg)
{
    Watch *w = arg;
    pump(0, w->e->id, w->stop);
    progress(w);
    return *w->stop;
}

static void read_words(Engine *e, Request *r)
{
    static uint8_t wanted[LONG_WORDS];
    Model *m = e->m;
    Ctx *c = r->c;
    int n = r->n, marks = model_marks(m);
    Watch watch = { e, &r->a.stop, r->cached, n, now() };
    model_stop_when(m, told_to_stop, &watch);
    for (int i = r->cached, end; i < n && !r->a.stop; i = end) {
        end = n - i < model_batch(m) ? n : i + model_batch(m);
        if (marks && r->begin > i && r->begin < end)
            end = r->begin;         // a pass ends where the mark goes
        int nw = end - i;
        memset(wanted, 0, nw);
        wanted[nw - 1] = end == n || end == r->begin;
        double t0 = e->debug ? now() : 0;
        if (model_forward(c, r->words + i, nw, wanted, h)) {
            r->a.stop = 1;
            break;
        }
        if (e->debug)
            pass_add(&r->dbg, 0, now() - t0, 0, 0);
        if (marks && end == r->begin)
            ctx_mark_begin(c, r->begin);
        watch.done = end;
        pump(0, e->id, &r->a.stop);
        progress(&watch);
    }
    model_stop_when(m, NULL, NULL);
}

static void read_prompt(Engine *e, Request *r)
{
    Model *m = e->m;
    model_parts(m, r->parts_write);             // from zero
    model_caps(m, e->try_read, e->try_read);
    model_phase(m, 0);
    if (e->debug)
        debug_start(e, &r->dbg);
    read_words(e, r);
    Ctx *c = r->c;
    if (r->held)
        ctx_again(c, r->held);
    else if (!model_marks(m) && r->begin && ctx_len(c) >= r->begin)
        ctx_mark_begin(c, r->begin);
    if (!r->a.stop && r->cached < r->n && r->begin != r->n)
        ctx_mark(c);                // the end of the prompt
    // the words read, without the answer: "save" writes these
    int beginning = model_marks(m) && r->begin == r->n;
    e->save_at = !r->a.stop && (r->a.max <= 1 || beginning) ? r->n : -1;
}

// The first word, or what a form dictates from the start. Returns the words that
// wait in `pending`; *chosen: the first of them is the only one and was chosen.
static int write_first(Engine *e, Request *r, int *chosen)
{
    Model *m = e->m;
    Answer *a = &r->a;
    *chosen = 1;
    if (a->stop || !a->max)
        return 0;
    model_pass(m, h, 1, r->full);
    const J *want_list = get(r->q, "want");
    if (want_list && want_list->type == '[') {
        model_pick(m, 0, NULL, &e->w);
        FILE *f = open_memstream(&r->extra, &r->extra_len);
        first_logprobs(e, &e->w, want_list, f);
        fclose(f);
        model_pass(m, h, 1, r->full);       // the pick may have masked scores
    }
    // forced beginning of a form: the model is not asked
    int np = forced(a, pending, 2048);
    if (np) {
        *chosen = 0;
    } else if (!a->done) {
        pending[0] = pick(a, 0);
        emit(a, pending[0]);
        memcpy(prev, h, model_width(m) * 4);
        np = 1;
        np += forced(a, pending + np, 2048);
        *chosen = np == 1;
    }
    return np;
}

// Guesses of the helper behind batch[0]: the number to check; *made: asked for.
static int guess(Engine *e, Request *r, int *made)
{
    double asked = now();
    int k = e->try_guess >= 0 ? e->try_guess : r->most;
    if (k > r->a.max - r->a.count)
        k = r->a.max - r->a.count;
    int free_choice = e->try_guess < 0 && !r->fixed;
    if (free_choice)
        k = how_many(&e->g, k);
    if (!k)
        return 0;
    k = model_draft(r->c, batch[0], prev, k, batch + 1, free_choice ? one_more : NULL, &e->g);
    keep(&e->g.guess, (now() - asked) / (k ? k : 1));
    if (free_choice) {
        *made = k;
        k = worth(&e->g, *made);
    }
    return k;
}

// Take words while the guess was right. batch: nf words, then k guesses, `made`
// of them asked for. Returns the words of the batch that stay in the chat; *np
// words wait in `pending`.
static int take_words(Engine *e, Request *r, int nf, int k, int made, double t0, int *np, int *chosen)
{
    Answer *a = &r->a;
    int width = model_width(e->m);
    for (int i = 0;; i++) {
        int word = pick(a, i);
        if (i == 0) {
            // the pick of the first state does the shared reading of the list
            keep(&e->g.pass[k + 1], now() - t0);
            r->passes++;
            r->draft_n += k;
        }
        memcpy(prev, h + (size_t)i * width, width * 4);
        int hit = i < k && word == batch[nf + i];
        if (i < k)
            e->g.hit = 0.92 * e->g.hit + 0.08 * hit;
        if (i < made)               // the first one not checked, too: its word is known now
            learn(&e->g, i, word == batch[nf + i]);
        r->draft_ok += hit;
        emit(a, word);
        int extra_n = forced(a, pending + 1, 2048);
        *chosen = !extra_n;
        if (!hit) {
            pending[0] = word;
            *np = 1 + extra_n;
            return nf + i;
        }
        if (!a->done && !extra_n)
            continue;
        memmove(pending, pending + 1, extra_n * sizeof *pending);
        *np = extra_n;
        return nf + i + 1;          // the guessed word is in the memory
    }
}

// One pass of writing: the waiting words and the guesses behind them.
static void write_pass(Engine *e, Request *r, int *np, int *chosen)
{
    Model *m = e->m;
    Ctx *c = r->c;
    Answer *a = &r->a;
    make_room(e, c, ctx_len(c) + *np + MAX_GUESS);
    double pass_from = e->debug ? now() : 0;
    int right_before = r->draft_ok;
    // a long forced run first, without output
    int from = 0;
    while (*np - from > BATCH - MAX_GUESS) {
        model_forward(c, pending + from, BATCH - MAX_GUESS, NULL, h);
        from += BATCH - MAX_GUESS;
    }
    int nf = *np - from;
    memcpy(batch, pending + from, nf * sizeof *batch);
    int made = 0, count_before = a->count;
    double asked = now();
    int k = *chosen && nf == 1 && model_helper(m) ? guess(e, r, &made) : 0;
    uint8_t want[BATCH] = { 0 };
    for (int i = nf - 1; i < nf + k; i++)
        want[i] = 1;
    int pos = ctx_len(c);
    double t0 = now();
    model_forward(c, batch, nf + k, want, h);
    model_pass(m, h, k + 1, r->full);
    int held = take_words(e, r, nf, k, made, t0, np, chosen);
    ctx_rewind(c, pos + held);
    if (nf == 1) {
        e->g.words = 0.97 * e->g.words + a->count - count_before;
        e->g.time = 0.97 * e->g.time + now() - asked;
    }
    tune(e);
    if (e->debug)
        pass_add(&r->dbg, 1, now() - pass_from, k, r->draft_ok - right_before);
}

static void write_answer(Engine *e, Request *r)
{
    Answer *a = &r->a;
    if (!a->max)
        a->done = 1;
    int chosen, np = write_first(e, r, &chosen);
    while (!a->done) {
        pump(0, e->id, &a->stop);
        if (a->stop)
            break;
        write_pass(e, r, &np, &chosen);
    }
    if (!a->out.stopped && a->out.sent < a->out.len)
        line(e, -1, a->out.text + a->out.sent, a->out.len - a->out.sent);
}

// The "done" line, with the debug log before it.
static void report(Engine *e, Request *r, ExpertStats *xp, int has_experts)
{
    Model *m = e->m;
    Answer *a = &r->a;
    model_parts(m, r->parts_write);
    if (has_experts)
        model_experts(m, &xp[1]);
    if (e->debug)
        debug_print(e, &r->dbg, r->parts_read, r->parts_write, r->read_s, r->write_s,
                    has_experts ? xp : NULL);
    printf("{\"id\":%s,\"done\":true,\"prompt_n\":%d,\"cached_n\":%d,\"n\":%d,\"read_s\":%.3f,"
           "\"write_s\":%.3f,\"passes\":%d,\"draft_n\":%d,\"draft_ok\":%d", e->id, r->n, r->cached,
           a->count, r->read_s, r->write_s, r->passes, r->draft_n, r->draft_ok);
    int cap = e->try_cap ? e->try_cap : e->cap, read_cap = e->try_read ? e->try_read : pool_size();
    printf(",\"cap\":%d,\"read_cap\":%d,\"parts\":{", cap < pool_size() ? cap : pool_size(),
           read_cap < pool_size() ? read_cap : pool_size());
    print_parts("read", r->parts_read, r->read_s);
    printf(",");
    print_parts("write", r->parts_write, r->write_s);
    printf("}");
    if (a->think_n)
        printf(",\"think_n\":%d", a->think_n);
    if (a->forced_on)
        printf(",\"forced_n\":%d,\"complete\":%s", a->forced_n,
               form_complete(&a->form) ? "true" : "false");
    if (has_experts) {          // of reading and writing together
        xp[0].ram = xp[1].ram;
        xp[0].loads += xp[1].loads;
        xp[0].mb += xp[1].mb;
        xp[0].wait_s += xp[1].wait_s;
        print_experts(&xp[0]);
    }
    printf("%s%s}\n", a->stop ? ",\"stopped\":true" : "", r->extra ? r->extra : "");
    fflush(stdout);
}

static void answer_request(Engine *e, Request *r)
{
    Model *m = e->m;
    double start = now();
    chat_for(e, r);
    read_prompt(e, r);
    r->read_s = now() - start;
    model_parts(m, r->parts_read);
    ExpertStats xp[2];
    int has_experts = model_experts(m, &xp[0]);
    double sec, bytes;
    model_ram_work(m, &sec, &bytes);            // only writing is measured
    writing_caps(e);
    model_phase(m, 1);
    start = now();
    write_answer(e, r);
    r->write_s = now() - start;
    if (r->a.forced_on && form_over)
        error(e, "choices: too many ways on at once");
    else
        report(e, r, xp, has_experts);
    model_answered(m);
}

static void generate(Engine *e, const J *q)
{
    Request r = { .q = q, .a.e = e };
    const char *bad = prompt_read(e, &r);
    if (!bad)
        bad = answer_read(e, &r);
    if (bad)
        error(e, bad);
    else
        answer_request(e, &r);
    free(r.dbg.ms[0]);
    free(r.dbg.ms[1]);
    free(r.extra);
    free(r.words);
    free(r.a.out.text);
    free(r.a.out.stop);
    form_free(&r.a.form);
}

static void command(Engine *e, const J *q, const char *cmd)
{
    const char *file = str(q, "file");
    int ok = 0, ram = 0;                        // ram: the reply says how many experts
    if (!strcmp(cmd, "held")) {     // what a request with this text would find; changes nothing
        const char *text = str(q, "text");
        int *words = NULL, reuse, common;
        int n = text && model_tok(e->m) ? encode(e, text, &words) : 0;
        if (n > 0) {
            if (holds_all(e, words, n, NULL))
                reuse = common = n;
            else
                longer_beginning(e, words, n, &reuse, &common);
            printf("{\"id\":%s,\"cmd\":\"held\",\"ok\":true,\"n\":%d,\"same\":%d,\"common\":%d}\n",
                   e->id, n, reuse, common);
            fflush(stdout);
            free(words);
            return;
        }
        free(words);
    } else if (!strcmp(cmd, "save")) {
        ok = file && !(e->save_at >= 0 ? ctx_save_at(e->c, e->save_at, file) : ctx_save(e->c, file));
    } else if (!strcmp(cmd, "load")) {
        Ctx *c = shorter_chat(e);
        ok = file && !ctx_load(c, file);
        if (ok) {
            e->c = c;
            e->save_at = -1;
            make_room(e, c, 0);
        }
    } else if (!strcmp(cmd, "list")) {
        ok = model_list(e->m, file) > 0;
    } else if (!strcmp(cmd, "quiet")) {
        model_quiet(e->m);
        ok = ram = 1;
        warming = 0;
    } else if (!strcmp(cmd, "wake")) {
        model_wake(e->m);
        ok = ram = 1;
        warming = model_marks(e->m);
    }
    printf("{\"id\":%s,\"cmd\":", e->id);
    print_string(cmd, strlen(cmd));
    printf(",\"ok\":%s", ok ? "true" : "false");
    if (ram)
        print_ram();
    puts("}");
    fflush(stdout);
}

// Waits for the next line. While experts are read in the background it looks
// now and then whether that is over, and says so once.
static void wait_line(void)
{
    int unused = 0;
    while (!in.first && !in.eof) {
        struct pollfd fd = { 0, POLLIN, 0 };
        if (warming && !poll(&fd, 1, 700)) {
            int state = model_warming(served);
            if (!state) {
                printf("{\"cmd\":\"warm\",\"ok\":true");
                print_ram();
                puts("}");
                fflush(stdout);
            }
            warming = state > 0;
            continue;
        }
        pump(1, NULL, &unused);
    }
}

static int usage(void)
{
    fputs("sme convert <model.gguf> <helper.gguf> <out.sme>\n"
          "sme run <model.sme> [-t threads for reading and writing, 0 = chosen] [-c context] [-l word list]\n"
          "        [-g most guesses] [-k words scored exactly] [-f 1: full output list]\n"
          "        [-m memory for experts, MB of 10^6 bytes]\n"
          "sme info <model.sme> [-l word list]\n", stderr);
    return 2;
}

#ifdef __aarch64__
// The kernels need dot product and half precision instructions: without them the
// first one would end the program without a word.
static int processor_fits(void)
{
    unsigned long need = HWCAP_ASIMDDP | HWCAP_ASIMDHP;
    return (getauxval(AT_HWCAP) & need) == need;
}
#endif

int main(int argc, char **argv)
{
#ifdef __aarch64__
    if (!processor_fits()) {
        fputs("This processor has no dot product or half precision instructions. "
              "A Raspberry Pi 5 is needed.\n", stderr);
        return NO_PROCESSOR;
    }
#endif
    if (argc == 5 && !strcmp(argv[1], "convert"))
        return sme_convert(argv[2], argv[3], argv[4]);
    if (argc < 3 || (strcmp(argv[1], "run") && strcmp(argv[1], "info")))
        return usage();
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    int threads = 0, context = 8192, most = MAX_GUESS, best = 0, full = 0;
    const char *list = NULL;
    long room_mb = -1;
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-t"))
            threads = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-c"))
            context = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-l"))
            list = argv[i + 1];
        else if (!strcmp(argv[i], "-g"))
            most = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-k"))
            best = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-f"))
            full = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-m"))
            room_mb = atol(argv[i + 1]);
        else
            return usage();
    }
    if (threads < 0 || context < 16 || context > 131072)
        return usage();
    // always 4 threads (or one per core): -t and "try" set how many take part
    int pool = cores < 4 ? (int)cores : 4;
    pool_start(threads > pool ? threads : pool);
    Engine e = { 0 };
    e.try_cap = e.try_read = threads;
    e.m = model_open(argv[2]);
    if (!e.m)
        return 1;
    served = e.m;
    model_room(e.m, room_mb);
    if (list && model_list(e.m, list) < (model_marks(e.m) ? 0 : 1)) {
        fprintf(stderr, "sme: cannot use the word list %s\n", list);
        return 1;
    }
    if (best)
        model_best(e.m, best);          // else what the model is made for
    if (!strcmp(argv[1], "info")) {
        model_info(e.m);
        return 0;
    }
    int vocab = model_vocab(e.m);
    e.chat[0] = ctx_new(e.m, context);
    e.chat[1] = ctx_new(e.m, context);
    e.c = e.chat[0];
    e.context = context;
    e.most = most;
    e.full = full;
    e.save_at = -1;
    // Gemma's end words are among the first 256; other models have theirs far up
    int top = model_marks(e.m) ? vocab : 256;
    for (int i = 0; i < top && i < vocab && e.n_end < 8; i++)
        if (is_end(model_tok(e.m), i))
            e.end[e.n_end++] = i;
    guessing_init(&e.g);
    e.cap = 4;                      // until measured
    e.try_guess = -1;
    e.w.id = malloc((size_t)vocab * sizeof *e.w.id);
    e.w.score = malloc((size_t)vocab * sizeof *e.w.score);
    e.allow = malloc(vocab);
    e.list = malloc(((size_t)vocab + 256) * sizeof *e.list);
    e.exact = malloc((F_FEW + 256) * sizeof *e.exact);

    for (;;) {
        wait_line();
        Line *l = in.first;
        if (!l)
            break;
        in.first = l->next;
        if (!in.first)
            in.last = &in.first;
        e.id = l->id;
        const J *jq = l->q;
        if (!jq || jq->type != '{') {
            error(&e, "not a JSON object");
        } else if (str(jq, "cmd")) {
            command(&e, jq, str(jq, "cmd"));
        } else if (l->cancelled) {
            printf("{\"id\":%s,\"done\":true,\"n\":0,\"stopped\":true", e.id);
            print_ram();
            puts("}");
            fflush(stdout);
        } else {
            generate(&e, jq);
        }
        json_free(l->q);
        free(l);
    }
    model_end(e.m);
    return 0;
}
