// Expert store: RAM slots, loader threads, and the rule for what stays:
// every use adds 1 to a score that fades by 0.99 per word; the lowest goes,
// but in a long pass not one of a layer that is still to come (store_ahead).
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "kernels.h"
#include "moe_store.h"
#include "pool.h"

#define ALIGN 4096                      // of direct reads
#define FADE 0.99
#define MAX_LOADERS 16

enum { ABSENT, LOADING, READY };

typedef struct {
    uint8_t *mem;                       // NULL: not in RAM
    int state, held, given;             // held by the present round; handed out
    double rank;                        // log(score) + word * -log(FADE)
} Expert;

struct Store {
    int n, fd, direct_fd, rows[3], cols[3];
    const uint64_t *off;
    const uint8_t *q41;
    Expert *e;
    int limit, count, warm, quit;       // slots allowed and in use
    int ahead, per;                     // store_ahead
    int *queue, head, tail;             // experts asked for (ring of n + 1)
    int *round, n_round, left;          // experts of the round, not yet handed out
    pthread_t thread[MAX_LOADERS];
    int n_thread, warm_loading;
    pthread_mutex_t lock;
    pthread_cond_t work, done;
    long loads, bytes;
    double wait_s;
};

#define die(...) (fprintf(stderr, "sme: " __VA_ARGS__), fputc('\n', stderr), exit(1))

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// ---- reading one expert ----
static size_t part_in_file(const Store *s, int id, int i)
{
    return (size_t)s->rows[i] * (s->cols[i] / 32) * (s->q41[3 * id + i] ? 20 : 18);
}

// reads len bytes at off into buf (aligned); returns where the first one is
static const uint8_t *read_at(Store *s, uint8_t *buf, size_t len, uint64_t off)
{
    if (s->direct_fd >= 0) {            // past the page cache: no second copy
        uint64_t from = off & ~(uint64_t)(ALIGN - 1);
        size_t skip = off - from, want = (skip + len + ALIGN - 1) & ~(size_t)(ALIGN - 1);
        ssize_t got = pread(s->direct_fd, buf, want, from);
        if (got >= (ssize_t)(skip + len))
            return buf + skip;
    }
    for (size_t done = 0; done < len; ) {
        ssize_t got = pread(s->fd, buf + done, len - done, off + done);
        if (got <= 0)
            die("cannot read the model file: %s", got ? strerror(errno) : "too short");
        done += got;
    }
    posix_fadvise(s->fd, off, len, POSIX_FADV_DONTNEED);
    return buf;
}

static void load(Store *s, int id, uint8_t *mem, uint8_t *buf)
{
    uint8_t *out = mem;
    for (int i = 0; i < 3; i++) {
        size_t len = part_in_file(s, id, i);
        const uint8_t *src = read_at(s, buf, len, s->off[3 * id + i]);
        // the Q4_1 offsets are not made here: they are always in RAM
        k_repack_q4(out, src, s->rows[i], s->cols[i] / 32, s->q41[3 * id + i] ? 20 : 18);
        out += (size_t)s->rows[i] / 4 * (s->cols[i] / 32) * 72;
    }
}

// ---- slots ----
// May expert a go before b? An expert not used in this long pass has faded by all
// its words, though its layer asks for it in a moment: the score alone would
// throw out just those.
static int goes_before(const Store *s, int a, int b)
{
    int later = a >= s->ahead;
    if (later != (b >= s->ahead))
        return !later;
    if (later && a / s->per != b / s->per)
        return a / s->per > b / s->per;         // needed last
    return s->e[a].rank < s->e[b].rank;
}

// the held, loading and absent ones stay; -1: nothing can go now
static int lowest(const Store *s)
{
    int best = -1;
    for (int i = 0; i < s->n; i++) {
        const Expert *e = &s->e[i];
        if (e->mem && e->state == READY && !e->held && (best < 0 || goes_before(s, i, best)))
            best = i;
    }
    return best;
}

static void give_back(Store *s, int id)
{
    munmap(s->e[id].mem, STORE_SLOT);
    s->e[id].mem = NULL;
    s->e[id].state = ABSENT;
    s->count--;
}

static void shrink(Store *s)
{
    int id;
    while (s->count > s->limit && (id = lowest(s)) >= 0)
        give_back(s, id);
}

static int loading(const Store *s)
{
    for (int i = 0; i < s->n; i++)
        if (s->e[i].mem && s->e[i].state == LOADING)
            return 1;
    return 0;
}

// a slot for expert id; the lock is held. 0: it got one elsewhere while we
// waited (only if the room grew meanwhile and warming took it).
static int take_slot(Store *s, int id)
{
    for (;;) {
        if (s->e[id].mem)
            return 0;
        shrink(s);
        if (s->count >= s->limit) {
            int old = lowest(s);
            if (old >= 0) {                         // its memory changes hands
                s->e[id].mem = s->e[old].mem;
                s->e[old].mem = NULL;
                s->e[old].state = ABSENT;
                return 1;
            }
            if (loading(s)) {                       // a load must end first
                pthread_cond_wait(&s->done, &s->lock);
                continue;
            }
            // only if the room became smaller while a round holds more: go over
        }
        void *p = mmap(NULL, STORE_SLOT, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED)
            die("no memory for an expert");
        s->e[id].mem = p;
        s->count++;
        return 1;
    }
}

// the best expert that is not in RAM and was ever used; -1: none
static int warm_next(const Store *s)
{
    int best = -1;
    for (int i = 0; i < s->n; i++) {
        const Expert *e = &s->e[i];
        if (!e->mem && s->off[3 * i] && e->rank > -INFINITY &&
            (best < 0 || e->rank > s->e[best].rank))
            best = i;
    }
    return best;
}

static void *loader(void *arg)
{
    Store *s = arg;
    pool_unpin();                                   // not on the main thread's core
    uint8_t *buf = aligned_alloc(ALIGN, STORE_PART * 2);
    if (!buf)
        die("no memory to load experts");
    pthread_mutex_lock(&s->lock);
    while (!s->quit) {
        int id = -1, warm = 0;
        if (s->head != s->tail) {                   // real requests first
            id = s->queue[s->head];
            s->head = (s->head + 1) % (s->n + 1);
        } else if (s->warm && s->count < s->limit) {
            id = warm_next(s);
            if (id < 0) {
                s->warm = 0;
                continue;
            }
            warm = 1;
            take_slot(s, id);                       // free room: does not wait
            s->e[id].state = LOADING;
            s->warm_loading++;
        }
        if (id < 0) {
            pthread_cond_wait(&s->work, &s->lock);
            continue;
        }
        uint8_t *mem = s->e[id].mem;
        pthread_mutex_unlock(&s->lock);
        load(s, id, mem, buf);
        pthread_mutex_lock(&s->lock);
        s->e[id].state = READY;
        s->warm_loading -= warm;
        s->loads++;
        for (int i = 0; i < 3; i++)
            s->bytes += part_in_file(s, id, i);
        pthread_cond_broadcast(&s->done);
    }
    pthread_mutex_unlock(&s->lock);
    free(buf);
    return NULL;
}

static void stop_loaders(Store *s)
{
    pthread_mutex_lock(&s->lock);
    s->quit = 1;
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->lock);
    for (int i = 0; i < s->n_thread; i++)
        pthread_join(s->thread[i], NULL);
    s->n_thread = 0;
    s->quit = 0;
}

void store_loaders(Store *s, int n)
{
    stop_loaders(s);
    n = n < 1 ? 1 : n > MAX_LOADERS ? MAX_LOADERS : n;
    for (int i = 0; i < n; i++)
        if (pthread_create(&s->thread[i], NULL, loader, s))
            die("cannot start a loader thread");
    s->n_thread = n;
}

Store *store_open(const char *gguf, int n, const uint64_t *off, const uint8_t *q41,
                  const int rows[3], const int cols[3])
{
    Store *s = calloc(1, sizeof *s);
    s->n = n;
    s->fd = open(gguf, O_RDONLY);
    if (s->fd < 0)
        die("%s: %s", gguf, strerror(errno));
    s->direct_fd = open(gguf, O_RDONLY | O_DIRECT);     // may be refused
    s->off = off;
    s->q41 = q41;
    size_t slot = 0;
    for (int i = 0; i < 3; i++) {
        s->rows[i] = rows[i];
        s->cols[i] = cols[i];
        slot += (size_t)rows[i] / 4 * (cols[i] / 32) * 72;
    }
    if (slot != STORE_SLOT)
        die("experts of another shape");
    s->e = calloc(n, sizeof *s->e);
    for (int i = 0; i < n; i++)
        s->e[i].rank = -INFINITY;
    s->queue = malloc((n + 1) * sizeof *s->queue);
    s->round = malloc(n * sizeof *s->round);
    s->limit = s->ahead = n;
    s->per = 1;
    pthread_mutex_init(&s->lock, NULL);
    pthread_cond_init(&s->work, NULL);
    pthread_cond_init(&s->done, NULL);
    store_loaders(s, 2);
    return s;
}

void store_close(Store *s)
{
    stop_loaders(s);
    for (int i = 0; i < s->n; i++)
        if (s->e[i].mem)
            give_back(s, i);
    close(s->fd);
    if (s->direct_fd >= 0)
        close(s->direct_fd);
    free(s->e);
    free(s->queue);
    free(s->round);
    free(s);
}

void store_room(Store *s, long bytes)
{
    pthread_mutex_lock(&s->lock);
    long slots = bytes / STORE_SLOT;
    s->limit = slots < STORE_MIN ? STORE_MIN : slots > s->n ? s->n : (int)slots;
    shrink(s);
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->lock);
}

void store_warm(Store *s)
{
    pthread_mutex_lock(&s->lock);
    s->warm = 1;
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->lock);
}

// warm stays set when the room is full: nothing more is read then
int store_warming(Store *s)
{
    pthread_mutex_lock(&s->lock);
    int on = s->warm_loading > 0 || (s->warm && s->count < s->limit);
    pthread_mutex_unlock(&s->lock);
    return on;
}

void store_ahead(Store *s, int from, int per)
{
    pthread_mutex_lock(&s->lock);
    s->ahead = from;
    s->per = per;
    pthread_mutex_unlock(&s->lock);
}

// ---- scores ----
// kept as a logarithm with the time added: no rank changes while time passes
static double faded(double rank, double now) { return exp(rank + now * log(FADE)); }

void store_used(Store *s, int id, double add, double now)
{
    pthread_mutex_lock(&s->lock);
    Expert *e = &s->e[id];
    e->rank = log(faded(e->rank, now) + add) - now * log(FADE);
    pthread_mutex_unlock(&s->lock);
}

void store_scores(Store *s, double now, double *score)
{
    pthread_mutex_lock(&s->lock);
    for (int i = 0; i < s->n; i++)
        score[i] = faded(s->e[i].rank, now);
    pthread_mutex_unlock(&s->lock);
}

void store_set_scores(Store *s, const double *score, double now)
{
    pthread_mutex_lock(&s->lock);
    for (int i = 0; i < s->n; i++)
        s->e[i].rank = score[i] > 0 ? log(score[i]) - now * log(FADE) : -INFINITY;
    pthread_mutex_unlock(&s->lock);
}

// ---- one round ----
int store_want(Store *s, int *e, int n, int most)
{
    pthread_mutex_lock(&s->lock);
    int k = n < most ? n : most;
    k = k < s->limit ? k : s->limit;
    // those in RAM to the front, so that they are used before they have to go
    int at = 0;
    for (int i = 0; i < n; i++)
        if (s->e[e[i]].mem) {
            int t = e[at];
            e[at++] = e[i];
            e[i] = t;
        }
    for (int i = 0; i < k; i++)
        s->e[e[i]].held = 1, s->e[e[i]].given = 0;
    for (int i = 0; i < k; i++) {
        Expert *x = &s->e[e[i]];
        if (x->mem || !take_slot(s, e[i]))
            continue;
        x->state = LOADING;
        s->queue[s->tail] = e[i];
        s->tail = (s->tail + 1) % (s->n + 1);
        pthread_cond_signal(&s->work);
    }
    memcpy(s->round, e, k * sizeof *e);
    s->n_round = s->left = k;
    pthread_mutex_unlock(&s->lock);
    return k;
}

int store_ready(Store *s, int *out)
{
    pthread_mutex_lock(&s->lock);
    int n = 0;
    double since = 0;
    while (s->left) {
        for (int i = 0; i < s->n_round; i++) {
            Expert *x = &s->e[s->round[i]];
            if (!x->given && x->state == READY) {
                x->given = 1;
                out[n++] = s->round[i];
            }
        }
        if (n)
            break;
        if (!since)
            since = now_s();
        pthread_cond_wait(&s->done, &s->lock);
    }
    s->left -= n;
    if (since)
        s->wait_s += now_s() - since;
    pthread_mutex_unlock(&s->lock);
    return n;
}

const uint8_t *store_mem(const Store *s, int e) { return s->e[e].mem; }

void store_done(Store *s)
{
    pthread_mutex_lock(&s->lock);
    for (int i = 0; i < s->n_round; i++)
        s->e[s->round[i]].held = 0;
    s->n_round = 0;
    shrink(s);                          // the room may have become smaller
    pthread_cond_broadcast(&s->work);
    pthread_mutex_unlock(&s->lock);
}

void store_counts(Store *s, long *loads, long *bytes, double *wait, int *in_ram, int *slots)
{
    pthread_mutex_lock(&s->lock);
    *loads = s->loads;
    *bytes = s->bytes;
    *wait = s->wait_s;
    s->loads = s->bytes = 0;
    s->wait_s = 0;
    *slots = s->limit;
    *in_ram = 0;
    for (int i = 0; i < s->n; i++)
        *in_ram += s->e[i].mem && s->e[i].state == READY;
    pthread_mutex_unlock(&s->lock);
}
