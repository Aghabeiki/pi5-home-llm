// A small fixed set of threads. The calling thread is worker 0.
#ifndef POOL_H
#define POOL_H

// id is 0..n-1, n is pool_size(). Every id runs exactly once per pool_run, at
// most once per pool_run_any.
typedef void (*pool_fn)(void *arg, int id, int n);

// Starts n workers in total (n - 1 new threads), pins them on ARM (a refusal is
// ignored) and lowers the priority to nice 5. Returns the number of workers
// that really run (at least 1). Calling it again restarts the pool.
int pool_start(int n);

// Runs fn on all workers and returns when all are done. Everything written
// before the call is seen by the workers, and everything they wrote is seen
// after it. Call it from one thread only, never from inside fn. Without
// pool_start it just calls fn(arg, 0, 1).
void pool_run(pool_fn fn, void *arg);

// For jobs that any number of workers can do, such as pieces taken from a
// shared counter: the caller always runs fn(arg, 0, n), the workers that are
// awake in time join it. Returns when the caller's call is done and every
// worker that joined has returned. A worker that comes later does not run it
// and never sees arg. max: at most this many threads take part, the caller
// included (below 2: the caller alone; no fixed ids, the first free workers).
// So fn must not count on any id but 0, and the caller's
// call must not return before all work is taken. Same rules as pool_run
// otherwise.
void pool_run_any(pool_fn fn, void *arg, int max);

// Counting for the debug log, off at the start. Running totals; late: the job
// was over when the worker came (not: turned away by the limit). sleeps: went to
// sleep in the kernel. waits, wait_ns: the caller waited for workers. wakes: it
// had to wake sleeping ones. Read them between jobs, from the calling thread.
#define POOL_MAX 64
typedef struct { long late[POOL_MAX], sleeps[POOL_MAX], waits, wait_ns, wakes; } PoolCounts;
void pool_count(int on);
void pool_counts(PoolCounts *c);

// For a thread that is no worker, such as one that reads from the card: a new
// thread inherits the one core of the thread that made it. This gives it all of
// them again.
void pool_unpin(void);

int pool_size(void);
void pool_stop(void);

#endif
