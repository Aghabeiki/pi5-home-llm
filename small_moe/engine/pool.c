// Threads that spin for a short time and then sleep on a futex. The spinning is
// bounded in time, not in turns, so a machine with more threads than free cores
// stays usable.
//
// Two kinds of job. pool_run: every worker runs it, the caller waits for all of
// them. pool_run_any: a worker registers in "gate" when it starts; the caller
// closes the gate after its own part and waits only for the registered ones.
// Such a job may have a limit: who finds the gate full goes back to waiting.
#define _GNU_SOURCE
#include <limits.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "pool.h"

#define MAX_THREADS 64
#define SPIN_NS 30000

// order: job number << 8 | most workers that may register << 1 | ANY
#define ANY 1u                  // lowest bit of "order": a pool_run_any job
// gate: job number << 15 | workers registered << 8 | OPEN | of them still busy
#define OPEN 0x80u
#define COUNT 0x7fu             // (MAX_THREADS fits)
#define JOINED (1u << 8)
#define JOB_BITS 0x1ffffu

// the stress test puts random delays here to widen the race windows
#ifdef POOL_STRESS
void pool_stress_delay(void);
#define RACE_POINT() pool_stress_delay()
#else
#define RACE_POINT() ((void)0)
#endif

static struct {
    _Alignas(64) _Atomic uint32_t order;        // see above
    _Atomic uint32_t sleepers;                  // workers in the futex
    _Alignas(64) _Atomic uint32_t gate;         // of the pool_run_any job
    _Alignas(64) _Atomic uint32_t left;         // workers still busy
    _Atomic uint32_t waiting;                   // the caller is in the futex
    _Alignas(64) pool_fn fn;
    void *arg;
    int n, want;                                // want: n as asked, for pinning
    atomic_int stop;
    uint32_t start;                             // value of order at pool_start
    pthread_t thread[MAX_THREADS];
    atomic_int count;                           // counting is on
    long waits, wait_ns, wakes;                 // of the caller
} pool = { .n = 1 };

// one cache line per worker, written by that worker only
static struct { _Alignas(64) atomic_long late, sleeps; } counted[MAX_THREADS];

static void count_one(atomic_long *c)
{
    if (atomic_load_explicit(&pool.count, memory_order_relaxed))
        atomic_store_explicit(c, atomic_load_explicit(c, memory_order_relaxed) + 1,
                              memory_order_relaxed);
}

void pool_count(int on) { atomic_store_explicit(&pool.count, on, memory_order_relaxed); }

void pool_counts(PoolCounts *c)
{
    for (int i = 0; i < MAX_THREADS; i++) {
        c->late[i] = atomic_load_explicit(&counted[i].late, memory_order_relaxed);
        c->sleeps[i] = atomic_load_explicit(&counted[i].sleeps, memory_order_relaxed);
    }
    c->waits = pool.waits;
    c->wait_ns = pool.wait_ns;
    c->wakes = pool.wakes;
}

static void pause_cpu(void)
{
#if defined(__aarch64__)
    __asm__ volatile("isb");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

static long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000L + t.tv_nsec;
}

static void futex_wait(_Atomic uint32_t *word, uint32_t seen)
{
    syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
}

static void futex_wake(_Atomic uint32_t *word)
{
    syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}

// Spin a little until *word differs from seen. 0 if it still does not.
static int spin(_Atomic uint32_t *word, uint32_t seen)
{
    long end = now_ns() + SPIN_NS;
    do {
        for (int i = 0; i < 64; i++) {
            if (atomic_load_explicit(word, memory_order_acquire) != seen)
                return 1;
            pause_cpu();
        }
    } while (now_ns() < end);
    return 0;
}

#ifdef __aarch64__
static cpu_set_t may;                           // cores before any pinning
static int pinned;
#endif

void pool_unpin(void)
{
#ifdef __aarch64__
    if (pinned)
        pthread_setaffinity_np(pthread_self(), sizeof may, &may);
#endif
}

static void settle(int id)
{
#ifdef __aarch64__
    // the id-th core this process may use
    if (pinned && CPU_COUNT(&may) >= pool.want) {
        cpu_set_t one;
        for (int c = 0, seen = 0; c < CPU_SETSIZE; c++)
            if (CPU_ISSET(c, &may) && seen++ == id) {
                CPU_ZERO(&one);
                CPU_SET(c, &one);
                pthread_setaffinity_np(pthread_self(), sizeof one, &one);
                break;
            }
    }
#else
    (void)id;
#endif
    // on Linux each thread has its own nice value; never raise the priority
    pid_t tid = (pid_t)syscall(SYS_gettid);
    if (getpriority(PRIO_PROCESS, tid) < 5)
        setpriority(PRIO_PROCESS, tid, 5);
}

// The caller waits for this word to change: a short spin, then the futex.
// "waiting" tells the workers that a wake-up is needed.
static void caller_wait(_Atomic uint32_t *word, uint32_t seen)
{
    if (spin(word, seen))
        return;
    // seq_cst, both: a worker that changes the word afterwards sees "waiting",
    // or we see its change here
    atomic_store_explicit(&pool.waiting, 1, memory_order_seq_cst);
    if (atomic_load_explicit(word, memory_order_seq_cst) == seen)
        futex_wait(word, seen);
    atomic_store_explicit(&pool.waiting, 0, memory_order_relaxed);
}

// Register in the open job number "job". 1: done, 0: "room" workers are
// registered already, -1: the job is closed or gone.
static int enter(uint32_t job, uint32_t room)
{
    // relaxed is enough to look: the gate was opened before "order" was
    // published, so we cannot see an older value than this job's
    uint32_t g = atomic_load_explicit(&pool.gate, memory_order_relaxed);
    // a place is not given out twice: at most "room" workers ever take part
    while ((g & OPEN) && g >> 15 == (job & JOB_BITS)) {
        if ((g >> 8 & COUNT) >= room)
            return 0;
        // acquire: pairs with the release that opened the gate (the counting
        // in between are read-modify-writes), so fn and arg are this job's
        if (atomic_compare_exchange_weak_explicit(&pool.gate, &g, g + JOINED + 1,
                memory_order_acquire, memory_order_relaxed))
            return 1;
    }
    return -1;
}

static void leave(void)
{
    // seq_cst: releases what this worker wrote to the caller that reads the
    // count, and is ordered before the look at "waiting"
    uint32_t g = atomic_fetch_sub_explicit(&pool.gate, 1, memory_order_seq_cst) - 1;
    if (!(g & (OPEN | COUNT)) && atomic_load_explicit(&pool.waiting, memory_order_seq_cst))
        futex_wake(&pool.gate);
}

static void *worker(void *p)
{
    int id = (int)(intptr_t)p;
    uint32_t seen = pool.start;
    settle(id);
    for (;;) {
        if (!spin(&pool.order, seen)) {
            count_one(&counted[id].sleeps);
            // seq_cst: pairs with hand_out, see there
            atomic_fetch_add_explicit(&pool.sleepers, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&pool.order, memory_order_seq_cst) == seen)
                futex_wait(&pool.order, seen);
            atomic_fetch_sub_explicit(&pool.sleepers, 1, memory_order_relaxed);
        }
        // acquire: pairs with hand_out, so fn, arg, stop and the gate are seen
        seen = atomic_load_explicit(&pool.order, memory_order_acquire);
        // relaxed: already ordered by the line above
        if (atomic_load_explicit(&pool.stop, memory_order_relaxed))
            return NULL;
        RACE_POINT();
        if (seen & ANY) {
            // else: too late or too many, touch nothing
            int in = enter(seen >> 8, seen >> 1 & COUNT);
            if (in < 0)
                count_one(&counted[id].late);
            if (in > 0) {
                RACE_POINT();
                pool.fn(pool.arg, id, pool.n);
                RACE_POINT();
                leave();
            }
        } else {                        // the caller waits for us: not stale
            pool.fn(pool.arg, id, pool.n);
            // seq_cst: releases our writes, ordered before reading "waiting"
            if (atomic_fetch_sub_explicit(&pool.left, 1, memory_order_seq_cst) == 1 &&
                atomic_load_explicit(&pool.waiting, memory_order_seq_cst))
                futex_wake(&pool.left);
        }
    }
}

// Publish a new job. Only the caller writes "order".
static void hand_out(uint32_t kind, uint32_t room)
{
    uint32_t next = ((atomic_load_explicit(&pool.order, memory_order_relaxed) >> 8) + 1) << 8 |
                    room << 1 | kind;
    // seq_cst: releases fn, arg and the gate to the workers, and either we see
    // a sleeper below or it sees the new order before it sleeps
    atomic_store_explicit(&pool.order, next, memory_order_seq_cst);
    if (atomic_load_explicit(&pool.sleepers, memory_order_seq_cst)) {
        if (atomic_load_explicit(&pool.count, memory_order_relaxed))
            pool.wakes++;
        futex_wake(&pool.order);
    }
}

int pool_start(int n)
{
    pool_stop();
    if (n < 1)
        n = 1;
    if (n > MAX_THREADS)
        n = MAX_THREADS;
    // relaxed, both: no worker exists yet, pthread_create orders them
    atomic_store_explicit(&pool.stop, 0, memory_order_relaxed);
    pool.start = atomic_load_explicit(&pool.order, memory_order_relaxed);
    pool.n = pool.want = n;     // workers read n only inside a job
#ifdef __aarch64__
    pinned = n > 1 && !sched_getaffinity(0, sizeof may, &may);
#endif
    int made = 1;
    while (made < n && !pthread_create(&pool.thread[made], NULL, worker,
                                       (void *)(intptr_t)made))
        made++;
    pool.n = made;
    settle(0);                  // after the others: they inherit the cores
    return made;
}

void pool_run(pool_fn fn, void *arg)
{
    if (pool.n == 1) {
        fn(arg, 0, 1);
        return;
    }
    pool.fn = fn;
    pool.arg = arg;
    // relaxed: published by the store in hand_out
    atomic_store_explicit(&pool.left, (uint32_t)pool.n - 1, memory_order_relaxed);
    hand_out(0, 0);
    fn(arg, 0, pool.n);
    uint32_t left;
    // acquire: pairs with the workers' decrements, so their results are seen
    while ((left = atomic_load_explicit(&pool.left, memory_order_acquire)) != 0)
        caller_wait(&pool.left, left);
}

void pool_run_any(pool_fn fn, void *arg, int max)
{
    if (pool.n == 1 || max <= 1) {
        fn(arg, 0, pool.n);
        return;
    }
    // no worker is registered now, so none reads these while we write
    pool.fn = fn;
    pool.arg = arg;
    uint32_t job = (atomic_load_explicit(&pool.order, memory_order_relaxed) >> 8) + 1;
    // release: a worker that registers sees fn, arg and all written before
    atomic_store_explicit(&pool.gate, job << 15 | OPEN, memory_order_release);
    hand_out(ANY, (uint32_t)(max > pool.n ? pool.n : max) - 1);
    fn(arg, 0, pool.n);
    RACE_POINT();
    // close. acquire: results of workers that have already left are seen
    uint32_t g = atomic_fetch_and_explicit(&pool.gate, ~OPEN, memory_order_acquire) & ~OPEN;
    if (!(g & COUNT))
        return;
    long since = atomic_load_explicit(&pool.count, memory_order_relaxed) ? now_ns() : 0;
    while (g & COUNT) {
        caller_wait(&pool.gate, g);
        // acquire: pairs with leave(), so the results are seen
        g = atomic_load_explicit(&pool.gate, memory_order_acquire);
    }
    if (since) {
        pool.waits++;
        pool.wait_ns += now_ns() - since;
    }
}

int pool_size(void)
{
    return pool.n;
}

void pool_stop(void)
{
    if (pool.n == 1)
        goto unpin;
    // relaxed: published by the store in hand_out
    atomic_store_explicit(&pool.stop, 1, memory_order_relaxed);
    hand_out(0, 0);
    for (int i = 1; i < pool.n; i++)
        pthread_join(pool.thread[i], NULL);
    pool.n = 1;
unpin:;
#ifdef __aarch64__
    if (pinned)                 // give the caller its cores back
        pthread_setaffinity_np(pthread_self(), sizeof may, &may);
    pinned = 0;
#endif
}
