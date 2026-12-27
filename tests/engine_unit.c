// The parts of the engine that need no model, one by one (tests/test_engine.py).
// With a model file as second argument also what only the model can show.
#define main sme_main
#include "engine.c"
#undef main

static void best_only(void)
{
    enum { N = 64 };
    float scores[N];
    for (int i = 0; i < N; i++)
        scores[i] = (float)((i * 37) % N) / N;      // close to each other
    int best = 0, other = 0;
    for (int i = 1; i < N; i++)
        if (scores[i] > scores[best])
            best = i;
    Choice c = { 1.0f, 0.0f, 64, 1 };
    for (int i = 0; i < 1000; i++)
        other += choose(scores, N, &c, 0) != best;
    printf("%d\n", other);
}

// add a piece as say() does and print what goes out
static void add(Text *t, const char *piece, int answer)
{
    size_t send = text_add(t, piece, (int)strlen(piece), answer, 0);
    fwrite(t->text + t->sent, 1, send, stdout);
    t->sent += send;
}

static void stops(const char *stop, int argc, char **argv)
{
    char *list[1] = { (char *)stop };
    Text t = { .stop = list, .nstop = 1 };
    for (int i = 0; i < argc && !t.stopped; i++)    // "t:" a thought, "a:" the answer
        add(&t, argv[i] + 2, argv[i][0] == 'a');
    printf("|%d|%d\n", t.stopped, t.begun);
    free(t.text);
}

static void marks(void)
{
    for (int late = 0; late < 2; late++) {
        Answer a = { .think_open = 1, .think_close = 2, .late_marks_text = late };
        const int words[] = { 1, 5, 2, 6, 1, 7, 2, 8 };     // open .. close, answer, open ..
        for (int i = 0; i < 8; i++) {
            printf("%d", in_thought(&a, words[i]));
            a.out.begun |= words[i] == 6;
        }
        printf("\n");
    }
}

static void say_progress(void)
{
    Engine e = { .id = "7" };
    int stop = 0;
    Watch w = { &e, &stop, 30, 100, now() };
    progress(&w);                   // too soon
    w.said -= 3;
    progress(&w);
    progress(&w);                   // said just now
    w.said -= 3;
    w.done = 100;                   // all read: nothing to say
    progress(&w);
}

// A chat that was long keeps its memory when a short beginning is copied into it.
static int copy_size(const char *path)
{
    pool_start(4);
    Model *m = model_open(path);
    if (!m || !model_marks(m))
        return 1;
    Ctx *a = ctx_new(m, 4096), *b = ctx_new(m, 4096);
    static int words[600];
    static uint8_t want[600];
    static float out[4096];
    for (int i = 0; i < 600; i++)
        words[i] = 1000 + i % 300;
    model_forward(a, words, 100, want, out);
    ctx_mark_begin(a, 100);
    model_forward(b, words, 600, want, out);
    int copied = ctx_copy(a, b, 100);
    printf("%d %d %d\n", copied, ctx_len(b), ctx_top(b));
    model_end(m);
    return 0;
}

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "";
    if (!strcmp(what, "top_p"))
        best_only();
    else if (!strcmp(what, "stops"))
        stops(argv[2], argc - 3, argv + 3);
    else if (!strcmp(what, "marks"))
        marks();
    else if (!strcmp(what, "progress"))
        say_progress();
    else if (!strcmp(what, "copy"))
        return copy_size(argv[2]);
    else
        return 2;
    return 0;
}
