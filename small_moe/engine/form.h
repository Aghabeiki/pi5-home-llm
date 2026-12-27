// Forced form: the answer must be one of a list of templates. Included by
// engine.c after its JSON reader.
//
// "choices": [[part, ...], ...] with the parts {"text":"..."},
// {"one_of":["...", ...]}, {"int":[min,max]}, {"string":n}, {"raw":n} and
// {"jump":[i, ...]}. A string part is the inside of a JSON string, a raw part is
// text as it is; the quotes or marks around them are fixed text. n is the most
// letters, below 0 for no limit. A mark of the model (a control or user defined
// word) is never part of raw text. Parts are numbered from 0 in their template; the
// number of parts means "the end". A part is followed by the next one, unless
// it says "next":[i, ...]. A jump has no text and goes on at one of its parts.
// Every such number is greater than the part's own, so there are no loops.
//
// The templates are followed byte by byte, so the model may cut the allowed text
// into words in any way it likes. The names of a one_of are kept sorted, and a
// state stands for the range of them that still fits.
#define F_STATES 8192           // more is an error, never a silent cut
#define F_TEMPLATES 256
#define F_PARTS 1024
#define F_NAMES 4096
#define F_FEW 4096              // up to this many allowed words are scored exactly

enum { P_TEXT, P_ONE, P_INT, P_STRING, P_RAW, P_JUMP };
enum { FIT_STRING = 1, FIT_RAW = 2 };   // a whole word is fine inside this kind of text

typedef struct {
    int type, n;                // n: names (sorted, no empty one), or most letters (-1: any)
    int empty;                  // text, one_of: it may also be nothing
    const char **text;          // point into the request
    long long min, max;
    int n_next;                 // the parts that may follow
    uint16_t *next;
} Part;

typedef struct { int n; Part *part; } Template;

typedef struct {                // one place a text can be in
    uint16_t tpl, part, pos;    // part == number of parts: the template is complete
    uint16_t lo, hi;            // text, one_of: names lo..hi-1 begin with these pos bytes
    uint16_t letters;           // string, raw: letters so far, counted only with a limit
    long long val;              // int: the size so far
    uint8_t digits, minus;      // int
    uint8_t esc, utf, lead;     // string, raw: in an escape, in a UTF-8 letter
} State;

typedef struct {
    int n, cap;
    State *s;
    int *slot;                  // hash table of 2 * cap places: state number + 1
} Set;

typedef struct {                // every word of the model by its bytes, sorted
    int n;
    int *id;                    // sorted place -> word number
    uint32_t *at;               // sorted place -> bytes (at[i + 1] - at[i])
    char *bytes;
    uint8_t *common;            // bytes shared with the word before
    uint8_t *fit;               // FIT_STRING: whole letters, no " \ or control; FIT_RAW:
    uint8_t *letters;           // whole letters, no mark. letters: how many (at most 255)
    int vocab;
    uint8_t *mark;              // by word number: a mark of the model
} Lexicon;

typedef struct {
    int n;
    Template *tpl;
    Set now;
} Form;

static int form_over;           // a set of states was full: the request fails

// ---- states ----
static unsigned state_hash(const State *s)
{
    const uint8_t *b = (const uint8_t *)s;
    unsigned h = 2166136261u;
    for (size_t i = 0; i < sizeof *s; i++)
        h = (h ^ b[i]) * 16777619u;
    return h ^ h >> 15;
}

static void set_clear(Set *set)
{
    if (set->n)
        memset(set->slot, 0, 2 * (size_t)set->cap * sizeof *set->slot);
    set->n = 0;
}

// the slot of s, or the empty one where it belongs
static unsigned set_find(const Set *set, const State *s)
{
    unsigned mask = 2 * set->cap - 1, i = state_hash(s) & mask;
    while (set->slot[i] && memcmp(&set->s[set->slot[i] - 1], s, sizeof *s))
        i = (i + 1) & mask;
    return i;
}

static void set_add(Set *set, const State *s)
{
    if (set->n == set->cap) {
        if (set->cap && set->slot[set_find(set, s)])
            return;
        if (set->cap >= F_STATES) {
            form_over = 1;
            return;
        }
        set->cap = set->cap ? 2 * set->cap : 16;
        set->s = realloc(set->s, set->cap * sizeof *set->s);
        free(set->slot);
        set->slot = calloc(2 * (size_t)set->cap, sizeof *set->slot);
        for (int i = 0; i < set->n; i++)
            set->slot[set_find(set, &set->s[i])] = i + 1;
    }
    unsigned at = set_find(set, s);
    if (set->slot[at])
        return;
    set->s[set->n] = *s;
    set->slot[at] = ++set->n;
}

static void set_free(Set *set)
{
    free(set->s);
    free(set->slot);
}

// Add the start of part p, and of every part that can be reached from it without
// a byte. All ways go forward, so one pass over the marked parts is enough.
static void enter(const Form *f, Set *set, int tpl, const uint16_t *to, int n_to)
{
    const Template *t = &f->tpl[tpl];
    static uint8_t mark[F_PARTS + 1];   // all zero between calls
    int first = t->n, last = 0;
    for (int i = 0; i < n_to; i++) {
        mark[to[i]] = 1;
        first = to[i] < first ? to[i] : first;
        last = to[i] > last ? to[i] : last;
    }
    for (int p = first; p <= last; p++) {
        if (!mark[p])
            continue;
        mark[p] = 0;
        State s;
        memset(&s, 0, sizeof s);
        s.tpl = tpl;
        s.part = p;
        if (p == t->n) {
            set_add(set, &s);
            continue;
        }
        const Part *part = &t->part[p];
        int skip = part->type == P_JUMP;
        if (part->type == P_TEXT || part->type == P_ONE) {
            s.hi = part->n;
            if (part->n)
                set_add(set, &s);
            skip = part->empty;
        } else if (part->type != P_JUMP) {
            set_add(set, &s);
            skip = part->type == P_STRING || part->type == P_RAW;    // may be empty
        }
        for (int i = 0; skip && i < part->n_next; i++) {
            mark[part->next[i]] = 1;
            last = part->next[i] > last ? part->next[i] : last;
        }
    }
}

// first name in lo..hi whose byte at pos is at least c (they are sorted by it)
static int name_bound(const Part *p, int lo, int hi, int pos, int c)
{
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if ((unsigned char)p->text[mid][pos] < c)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

// is there a number in [min,max] whose size starts with the digits of v?
static int number_can(const Part *p, long long v, int minus)
{
    long long low = minus ? -p->max : p->min, high = minus ? -p->min : p->max;
    if (low < 0)
        low = 0;
    if (high < low)
        return 0;
    if (v == 0)                 // "0" cannot go on
        return low == 0 && !minus;
    for (long long a = v, b = v; a <= high; a *= 10, b = b * 10 + 9) {
        if (b >= low)
            return 1;
        if (a > 100000000000000000LL)
            break;
    }
    return 0;
}

// one byte from one state; the states that follow go into `to`
static void step(const Form *f, const State *from, int c, Set *to)
{
    const Template *t = &f->tpl[from->tpl];
    if (from->part >= t->n)
        return;
    const Part *p = &t->part[from->part];
    State s = *from;
    if (p->type == P_TEXT || p->type == P_ONE) {
        if (!c)
            return;
        int lo = name_bound(p, s.lo, s.hi, s.pos, c);
        int hi = name_bound(p, lo, s.hi, s.pos, c + 1);
        if (lo == hi)
            return;
        s.pos++;
        s.lo = lo;
        s.hi = hi;
        int done = !p->text[lo][s.pos];     // the shortest sorts first
        if (done)
            s.lo++;
        if (s.lo < s.hi)
            set_add(to, &s);
        if (done)
            enter(f, to, s.tpl, p->next, p->n_next);
        return;
    }
    if (p->type == P_INT) {
        if (c == '-' && !s.digits && !s.minus && p->min < 0) {
            s.minus = 1;
            set_add(to, &s);
            return;
        }
        if (c < '0' || c > '9' || (s.digits && s.val == 0) || s.digits >= 17)
            return;
        s.val = s.val * 10 + (c - '0');
        s.digits++;
        if (!number_can(p, s.val, s.minus))
            return;
        set_add(to, &s);
        long long v = s.minus ? -s.val : s.val;
        if (v >= p->min && v <= p->max)
            enter(f, to, s.tpl, p->next, p->n_next);
        return;
    }
    // inside a JSON string, or raw text
    if (s.esc == 1) {
        if (c == 'u')
            s.esc = 5;
        else if (c && strchr("\"\\/bfnrt", c))
            s.esc = 0;
        else
            return;
    } else if (s.esc) {
        if (!isxdigit(c))
            return;
        s.esc = s.esc == 2 ? 0 : s.esc - 1;
    } else if (s.utf) {
        int lo = s.lead == 0xe0 ? 0xa0 : s.lead == 0xf0 ? 0x90 : 0x80;
        int hi = s.lead == 0xed ? 0x9f : s.lead == 0xf4 ? 0x8f : 0xbf;
        if (c < lo || c > hi)
            return;
        s.utf--;
        s.lead = 0;
    } else {
        int control = c < 0x20 && !(p->type == P_RAW && (c == '\t' || c == '\n' || c == '\r'));
        if (control || (c == '"' && p->type == P_STRING) || (c >= 0x80 && c < 0xc2) || c > 0xf4 ||
            (p->n >= 0 && s.letters >= p->n))
            return;
        s.letters += p->n >= 0;
        if (c == '\\' && p->type == P_STRING)
            s.esc = 1;
        else if (c >= 0xc2) {
            s.utf = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : 1;
            s.lead = c;
        }
    }
    set_add(to, &s);
    if (!s.esc && !s.utf)
        enter(f, to, s.tpl, p->next, p->n_next);
}

static void set_step(const Form *f, const Set *from, int c, Set *to)
{
    set_clear(to);
    for (int i = 0; i < from->n; i++)
        step(f, &from->s[i], c, to);
}

static int in_raw(const Form *f, const State *s)
{
    const Template *t = &f->tpl[s->tpl];
    return s->part < t->n && t->part[s->part].type == P_RAW;
}

// The states after the bytes of one word, into *out (to be freed); returns how
// many. A mark of the model is fixed text only: it ends raw text, never adds to it.
static int word_states(const Form *f, const char *bytes, int n, int mark, Set *out)
{
    Set a = { 0 }, b = { 0 };
    for (int i = 0; i < f->now.n; i++)
        if (!mark || !in_raw(f, &f->now.s[i]))
            set_add(&a, &f->now.s[i]);
    for (int i = 0; i < n && a.n; i++) {
        set_step(f, &a, (unsigned char)bytes[i], &b);
        Set x = a;
        a = b;
        b = x;
    }
    set_free(&b);
    *out = a;
    return n > 0 ? a.n : 0;
}

// the form after these bytes (one word); 0 and no change if they do not fit
static int form_word(Form *f, const char *bytes, int n, int mark)
{
    Set a;
    int ok = word_states(f, bytes, n, mark, &a) > 0;
    if (ok) {
        Set x = f->now;
        f->now = a;
        a = x;
    }
    set_free(&a);
    return ok;
}

static int form_complete(const Form *f)
{
    for (int i = 0; i < f->now.n; i++)
        if (f->now.s[i].part >= f->tpl[f->now.s[i].tpl].n)
            return 1;
    return 0;
}

static void form_free(Form *f)
{
    for (int t = 0; t < f->n; t++) {
        for (int p = 0; p < f->tpl[t].n; p++) {
            free(f->tpl[t].part[p].text);
            free(f->tpl[t].part[p].next);
        }
        free(f->tpl[t].part);
    }
    free(f->tpl);
    set_free(&f->now);
    memset(f, 0, sizeof *f);
}

static int by_text(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

// sort the names, take out doubles and the empty one
static int names_ready(Part *part, int n)
{
    for (int i = 0; i < n; i++)
        if (strlen(part->text[i]) > 60000)
            return 0;
    qsort(part->text, n, sizeof *part->text, by_text);
    for (int i = 0; i < n; i++) {
        if (!part->text[i][0])
            part->empty = 1;
        else if (!part->n || strcmp(part->text[part->n - 1], part->text[i]))
            part->text[part->n++] = part->text[i];
    }
    return 1;
}

// the list of a "next" or "jump" of part number at, in a template of n parts
static const char *list_read(Part *part, const J *v, int at, int n)
{
    static char bad[160];
    snprintf(bad, sizeof bad, "part %d: next and jump need a list of part numbers from %d to %d "
             "(a part can only go forward)", at, at + 1, n);
    if (v->type != '[' || !v->child)
        return bad;
    int count = 0;
    for (const J *a = v->child; a; a = a->next, count++)
        if (a->type != 'n' || !(a->num > at && a->num <= n) || a->num != (int)a->num || count >= n)
            return bad;
    part->next = malloc(count * sizeof *part->next);
    for (const J *a = v->child; a; a = a->next)
        part->next[part->n_next++] = (uint16_t)a->num;
    return NULL;
}

static const char *part_read(Part *part, const J *p, int at, int n)
{
    const J *v = NULL, *next = NULL;
    for (const J *c = p->type == '{' ? p->child : NULL; c; c = c->next) {
        if (!c->key)
            return "a part must be an object";
        if (!strcmp(c->key, "next") && !next)
            next = c;
        else if (!v)
            v = c;
        else
            return "a part has one kind and at most one next";
    }
    if (!v)
        return "a part must be an object with a kind";
    if (!strcmp(v->key, "text") && v->type == '"') {
        part->type = P_TEXT;
        part->text = malloc(sizeof *part->text);
        part->text[0] = v->str;
        if (!names_ready(part, 1))
            return "a text is too long";
    } else if (!strcmp(v->key, "one_of") && v->type == '[') {
        part->type = P_ONE;
        int count = 0, i = 0;
        for (const J *a = v->child; a; a = a->next)
            count++;
        if (!count || count > F_NAMES)
            return "one_of needs 1 to 4096 texts";
        part->text = malloc(count * sizeof *part->text);
        for (const J *a = v->child; a; a = a->next) {
            if (a->type != '"')
                return "one_of holds texts";
            part->text[i++] = a->str;
        }
        if (!names_ready(part, count))
            return "a text is too long";
    } else if (!strcmp(v->key, "int") && v->type == '[' && v->child && v->child->next) {
        part->type = P_INT;
        part->min = (long long)v->child->num;
        part->max = (long long)v->child->next->num;
        if (part->min > part->max || part->min < -1000000000000LL || part->max > 1000000000000LL)
            return "int needs [min,max]";
    } else if ((!strcmp(v->key, "string") || !strcmp(v->key, "raw")) && v->type == 'n') {
        part->type = v->key[0] == 's' ? P_STRING : P_RAW;
        part->n = v->num < 0 ? -1 : v->num > 60000 ? 60000 : (int)v->num;
    } else if (!strcmp(v->key, "jump")) {
        part->type = P_JUMP;
        if (next)
            return "a jump takes no next";
        return list_read(part, v, at, n);
    } else {
        return "unknown part";
    }
    if (next)
        return list_read(part, next, at, n);
    part->next = malloc(sizeof *part->next);
    part->next[0] = at + 1;
    part->n_next = 1;
    return NULL;
}

// NULL, or what is wrong with "choices"
static const char *form_read(Form *f, const J *j)
{
    memset(f, 0, sizeof *f);
    form_over = 0;
    int n = 0;
    for (const J *t = j->child; t; t = t->next)
        n++;
    if (j->type != '[' || !n || n > F_TEMPLATES)
        return "choices must be a list of 1 to 256 templates";
    f->tpl = calloc(n, sizeof *f->tpl);
    for (const J *t = j->child; t; t = t->next) {
        Template *tpl = &f->tpl[f->n++];
        int parts = 0;
        for (const J *p = t->child; p; p = p->next)
            parts++;
        if (t->type != '[' || !parts || parts > F_PARTS)
            return "a template must be a list of 1 to 1024 parts";
        tpl->part = calloc(parts, sizeof *tpl->part);
        for (const J *p = t->child; p; p = p->next) {
            const char *bad = part_read(&tpl->part[tpl->n], p, tpl->n, parts);
            tpl->n++;
            if (bad)
                return bad;
        }
    }
    uint16_t start = 0;
    for (int t = 0; t < f->n; t++)
        enter(f, &f->now, t, &start, 1);
    return form_over ? "choices: too many ways on at once" : NULL;
}

// ---- all words of the model, sorted by their bytes ----
static const char *lex_pool;
static const uint32_t *lex_off;

static int lex_order(const void *a, const void *b)
{
    int x = *(const int *)a, y = *(const int *)b;
    size_t nx = lex_off[x + 1] - lex_off[x], ny = lex_off[y + 1] - lex_off[y];
    int c = memcmp(lex_pool + lex_off[x], lex_pool + lex_off[y], nx < ny ? nx : ny);
    return c ? c : nx < ny ? -1 : nx > ny ? 1 : x - y;
}

static Lexicon *lex_build(const Tok *tok)
{
    int n = tok_count(tok);
    uint32_t *off = malloc((n + 1) * sizeof *off);
    size_t len = 0, cap = 1 << 22;
    char *pool = malloc(cap), piece[TOK_PIECE_MAX];
    Lexicon *x = calloc(1, sizeof *x);
    x->id = malloc(n * sizeof *x->id);
    x->vocab = n;
    x->mark = malloc(n);
    for (int i = 0; i < n; i++) {
        x->mark[i] = tok_is_mark(tok, i);
        int l = tok_decode(tok, i, piece);
        off[i] = len;
        if (len + l + 1 > cap)
            pool = realloc(pool, cap *= 2);
        memcpy(pool + len, piece, l);
        len += l;
        // marks such as <turn|> are one word only as special text: never part of a form
        int special = 0;
        if (l > 1 && piece[0] == '<') {
            int got[2];
            special = tok_encode(tok, piece, 0, got, 2) != 1 || got[0] != i;
        }
        if (l && !special && !tok_is_end(tok, i))
            x->id[x->n++] = i;
    }
    off[n] = len;
    lex_pool = pool;
    lex_off = off;
    qsort(x->id, x->n, sizeof *x->id, lex_order);
    x->at = malloc((x->n + 1) * sizeof *x->at);
    x->bytes = malloc(len + 1);
    x->common = malloc(x->n);
    x->fit = malloc(x->n);
    x->letters = malloc(x->n);
    size_t to = 0;
    for (int i = 0; i < x->n; i++) {
        int id = x->id[i];
        size_t l = off[id + 1] - off[id];
        const unsigned char *s = (const unsigned char *)pool + off[id];
        x->at[i] = to;
        memcpy(x->bytes + to, s, l);
        int c = 0;
        if (i)
            while (c < 255 && c < (int)l && c < (int)(to - x->at[i - 1]) &&
                   x->bytes[x->at[i - 1] + c] == x->bytes[to + c])
                c++;
        x->common[i] = c;
        int string = 1, raw = !x->mark[id], letters = 0;
        for (size_t k = 0; k < l && (string || raw); letters++) {
            int u = utf8_len(s + k, l - k);
            if (u <= 0 || (u > 1 && ((s[k] == 0xe0 && s[k + 1] < 0xa0) || (s[k] == 0xed && s[k + 1] > 0x9f) ||
                                     (s[k] == 0xf0 && s[k + 1] < 0x90) || (s[k] == 0xf4 && s[k + 1] > 0x8f)))) {
                string = raw = 0;
                break;
            }
            if (s[k] < 0x20 && s[k] != '\t' && s[k] != '\n' && s[k] != '\r')
                raw = 0;
            if (s[k] < 0x20 || s[k] == '"' || s[k] == '\\')
                string = 0;
            k += u;
        }
        x->fit[i] = (string ? FIT_STRING : 0) | (raw ? FIT_RAW : 0);
        x->letters[i] = letters < 255 ? letters : 255;
        to += l;
    }
    x->at[x->n] = to;
    free(pool);
    free(off);
    return x;
}

// is this word of a form that is inside a text, whatever its letters are?
static inline int fits_text(const Lexicon *x, int i, const int room[2])
{
    return (x->fit[i] & FIT_STRING && x->letters[i] <= room[0]) ||
           (x->fit[i] & FIT_RAW && x->letters[i] <= room[1]);
}

// allow[word] = 1 for every word that can come next; their numbers into list
// (room for all). Returns how many.
static int form_allowed(const Form *f, const Lexicon *x, uint8_t *allow, int vocab, int *list)
{
    // room: the most letters that a JSON string and raw text still take, -1 if not in one
    int n = 0, room[2] = { -1, -1 }, raw = 0;
    memset(allow, 0, vocab);
    for (int i = 0; i < f->now.n; i++) {
        const State *s = &f->now.s[i];
        const Template *t = &f->tpl[s->tpl];
        const Part *p = s->part < t->n ? &t->part[s->part] : NULL;
        if (!p || (p->type != P_STRING && p->type != P_RAW))
            continue;
        raw |= p->type == P_RAW;
        int left = p->n < 0 ? INT32_MAX : p->n - s->letters;
        if (!s->esc && !s->utf && left > 0 && left > room[p->type == P_RAW])
            room[p->type == P_RAW] = left;
    }
    static Set depth[258];
    set_clear(&depth[0]);
    for (int i = 0; i < f->now.n; i++)
        set_add(&depth[0], &f->now.s[i]);
    int good = 0, dead = 1 << 30;   // depth[1..good] match the word before; dead: no states here
    for (int i = 0; i < x->n; i++) {
        const char *s = x->bytes + x->at[i];
        int len = x->at[i + 1] - x->at[i], common = x->common[i];
        if (common < good)
            good = common;
        if (raw && x->mark[x->id[i]]) {     // few words: each on its own, without raw text
            Set after;
            int fits = word_states(f, s, len, 1, &after) > 0;
            set_free(&after);
            good = 0;
            dead = 1 << 30;
            if (fits)
                goto yes;
            continue;
        }
        if (dead <= common) {   // the shared beginning already failed
            if (fits_text(x, i, room))
                goto yes;
            continue;
        }
        dead = 1 << 30;
        if (fits_text(x, i, room))
            goto yes;
        {
            int d = good;
            for (; d < len && d < 256; d++) {
                set_step(f, &depth[d], (unsigned char)s[d], &depth[d + 1]);
                if (!depth[d + 1].n) {
                    dead = d + 1;
                    break;
                }
            }
            good = d;
            if (d < len)
                continue;
        }
    yes:
        allow[x->id[i]] = 1;
        list[n++] = x->id[i];
    }
    return n;
}

// The texts that are fixed from here: every way on, up to the next free part.
// "full": there are too many ways to list.
typedef struct {
    const Form *f;
    char *out[64], buf[2048];
    int n, full, budget;
} Rests;

static void rests_end(Rests *r, size_t len)
{
    r->buf[len] = 0;
    for (int i = 0; i < r->n; i++)
        if (!strcmp(r->out[i], r->buf))
            return;
    if (r->n == 64)
        r->full = 1;
    else
        r->out[r->n++] = strdup(r->buf);
}

static void rests(Rests *r, int tpl, int part, size_t len);

// the names lo..hi-1 from byte pos on, and what follows each
static void rests_names(Rests *r, int tpl, const Part *p, int lo, int hi, int pos, size_t len)
{
    for (int a = lo; a < hi && !r->full; a++) {
        const char *s = p->text[a] + pos;
        size_t l = strlen(s);
        if (len + l >= sizeof r->buf - 1) {
            r->full = 1;
            return;
        }
        for (int i = 0; i < p->n_next && !r->full; i++) {
            memcpy(r->buf + len, s, l);
            rests(r, tpl, p->next[i], len + l);
        }
    }
}

static void rests(Rests *r, int tpl, int part, size_t len)
{
    const Template *t = &r->f->tpl[tpl];
    if (r->full || r->budget-- <= 0) {
        r->full = 1;
        return;
    }
    const Part *p = part < t->n ? &t->part[part] : NULL;
    if (p && (p->type == P_TEXT || p->type == P_ONE)) {
        for (int i = 0; p->empty && i < p->n_next; i++)
            rests(r, tpl, p->next[i], len);
        rests_names(r, tpl, p, 0, p->n, 0, len);
    } else if (p && p->type == P_JUMP) {
        for (int i = 0; i < p->n_next; i++)
            rests(r, tpl, p->next[i], len);
    } else {
        rests_end(r, len);          // free or complete: nothing fixed
    }
}

// For many ways: from one state, only the text up to the first place with more
// than one way. Returns its length.
static size_t rest_single(const Form *f, const State *s, char *one, size_t max)
{
    const Template *t = &f->tpl[s->tpl];
    size_t len = 0;
    int part = s->part, lo = s->lo, hi = s->hi, pos = s->pos;
    while (part < t->n) {
        const Part *p = &t->part[part];
        if (p->type == P_JUMP && p->n_next == 1) {
            part = p->next[0];
        } else if ((p->type == P_TEXT || p->type == P_ONE) && hi > lo) {
            // sorted: what the first and the last share, all share
            const char *a = p->text[lo] + pos, *b = p->text[hi - 1] + pos;
            size_t l = 0;
            while (a[l] && a[l] == b[l] && len + l < max)
                l++;
            memcpy(one + len, a, l);
            len += l;
            if (hi - lo > 1 || p->empty || p->n_next != 1 || a[l]) {
                // a space at a cut belongs to the word that follows it
                while (len && one[len - 1] == ' ')
                    len--;
                break;
            }
            part = p->next[0];
        } else {
            break;
        }
        pos = lo = 0;
        hi = part < t->n ? t->part[part].n : 0;
    }
    // no part of a UTF-8 letter at the end
    size_t at = len;
    while (at && ((unsigned char)one[at - 1] & 0xc0) == 0x80)
        at--;
    if (at && (unsigned char)one[at - 1] >= 0xc0) {
        unsigned c = (unsigned char)one[at - 1];
        if (len - (at - 1) < (c >= 0xf0 ? 4u : c >= 0xe0 ? 3u : 2u))
            len = at - 1;
    }
    one[len] = 0;
    return len;
}

// words that every way on begins with (no model decision needed); how many
static int form_forced(const Form *f, const Tok *tok, int *words, int max)
{
    static Rests r;
    r.f = f;
    r.n = r.full = 0;
    r.budget = 4096;
    int have = 0;
    for (int i = 0; i < f->now.n && !r.full; i++) {
        const State *s = &f->now.s[i];
        const Template *t = &f->tpl[s->tpl];
        const Part *p = s->part < t->n ? &t->part[s->part] : NULL;
        if (p && (p->type == P_TEXT || p->type == P_ONE))
            rests_names(&r, s->tpl, p, s->lo, s->hi, s->pos, 0);
        else
            rests_end(&r, 0);       // free or complete: nothing fixed
    }
    int *first = malloc(2 * 1024 * sizeof *first), *other = first + 1024;
    int count = r.full ? f->now.n : r.n;
    char one[2048], last[2048];
    for (int i = 0; i < count; i++) {
        const char *text = r.full ? one : r.out[i];
        if (r.full) {
            rest_single(f, &f->now.s[i], one, sizeof one - 1);
            if (i && !strcmp(one, last))
                continue;
            strcpy(last, one);
        }
        int m = tok_encode(tok, text, 0, i ? other : first, 1024);
        m = m < 0 ? 0 : m > 1024 ? 1024 : m;
        if (!i) {
            have = m;
        } else {
            int k = 0;
            while (k < have && k < m && first[k] == other[k])
                k++;
            have = k;
        }
        if (!have)
            break;
    }
    if (have > max)
        have = max;
    memcpy(words, first, have * sizeof *words);
    free(first);
    for (int i = 0; i < r.n; i++)
        free(r.out[i]);
    return have;
}
