// The phone version (safetensors, 2 and 4 bits, fixed ranges) + Q4_0 helper ->
// converted file. The two word tables stay in the source file.
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "convert.h"
#include "kernels.h"

#define LM "model.language_model."

// ---- reading safetensors ----
// 8 bytes of length, a JSON header, the data. Offsets count from the data.
typedef struct { const uint8_t *map, *data; const char *head, *head_end; uint64_t size; } Safe;
typedef struct { char type[8]; uint64_t dim[3], size; const uint8_t *p; uint64_t off; } STensor;

static void safe_open(Safe *s, const char *path)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || st.st_size < 16)
        die("%s: %s", path, strerror(errno));
    s->size = st.st_size;
    s->map = mmap(NULL, s->size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (s->map == MAP_FAILED)
        die("mmap %s", path);
    close(fd);
    uint64_t n;
    memcpy(&n, s->map, 8);
    if (n > s->size - 8 || s->map[8] != '{')
        die("%s is neither a GGUF nor a safetensors file", path);
    // a copy with an end mark, for the string functions
    char *head = malloc(n + 1);
    memcpy(head, s->map + 8, n);
    head[n] = 0;
    s->head = head;
    s->head_end = head + n;
    s->data = s->map + 8 + n;
}

static const char *after(const char *p, const char *end, const char *key)
{
    const char *q = strstr(p, key);
    if (!q || q >= end)
        die("safetensors header: %s missing", key);
    return q + strlen(key);
}

static int numbers(const char *p, uint64_t *out, int max)
{
    int n = 0;
    while (n < max && *p >= '0' && *p <= '9') {
        char *next;
        out[n++] = strtoull(p, &next, 10);
        p = *next == ',' ? next + 1 : next;
    }
    return n;
}

// 0 if the file has no tensor of this name
static int safe_has(const Safe *s, const char *name)
{
    char key[200];
    snprintf(key, sizeof key, "\"%s\":{", name);
    return strstr(s->head, key) != NULL;
}

static STensor get(const Safe *s, const char *type, const char *fmt, int layer, const char *part)
{
    char name[160], key[200];
    snprintf(name, sizeof name, fmt, layer, part);
    snprintf(key, sizeof key, "\"%s\":{", name);
    const char *p = strstr(s->head, key);
    if (!p)
        die("tensor %s missing", name);
    p += strlen(key) - 1;
    const char *end = strchr(p, '}');
    if (!end)
        die("safetensors header");
    STensor t = { .dim = { 1, 1, 1 } };
    const char *d = after(p, end, "\"dtype\":\"");
    snprintf(t.type, sizeof t.type, "%.*s", (int)strcspn(d, "\""), d);
    uint64_t range[2];
    numbers(after(p, end, "\"shape\":["), t.dim, 3);
    if (numbers(after(p, end, "\"data_offsets\":["), range, 2) != 2 || range[1] < range[0] ||
        range[1] > s->size - (uint64_t)(s->data - s->map))
        die("%s: bad offsets", name);
    if (strcmp(t.type, type))
        die("%s: %s, expected %s", name, t.type, type);
    t.size = range[1] - range[0];
    t.p = s->data + range[0];
    t.off = (uint64_t)(t.p - s->map);
    uint64_t each = !strcmp(type, "F32") ? 4 : !strcmp(type, "BF16") ? 2 : 1;
    if (t.size != t.dim[0] * t.dim[1] * t.dim[2] * each)
        die("%s: size and shape differ", name);
    return t;
}

#define LAYER LM "layers.%d.%s"
#define ONE "%2$s"              // a name without a layer number

static float one(const Safe *s, int layer, const char *part)
{
    STensor t = get(s, "F32", LAYER, layer, part);
    float v;
    memcpy(&v, t.p, 4);
    return v;
}

static float from_bf16(const uint8_t *p)
{
    uint32_t bits = (uint32_t)(p[0] | p[1] << 8) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// ---- writing ----
static void w_bf16(Out *o, const STensor *t, const char *as)
{
    uint32_t n = (uint32_t)(t->dim[0] * t->dim[1]);
    SmeTensor *e = entry(o, as, T_F32, 1, n);
    for (uint32_t i = 0; i < n; i++) {
        float v = from_bf16(t->p + 2 * (size_t)i);
        put(o, &v, 4);
    }
    end_entry(o, e);
}

static void w_floats(Out *o, const char *as, const float *v, uint32_t n)
{
    SmeTensor *e = entry(o, as, T_F32, 1, n);
    put(o, v, (size_t)n * 4);
    end_entry(o, e);
}

// The ranges of a matrix: "<as>.r" = {si, so}.
static void ranges(Out *o, const Safe *s, int l, const char *name, const char *as, float *r)
{
    char part[96], full[64];
    snprintf(part, sizeof part, "%s.input_activation_scale", name);
    r[0] = one(s, l, part);
    snprintf(part, sizeof part, "%s.output_activation_scale", name);
    r[1] = one(s, l, part);
    if (!(r[0] > 0) || !(r[1] > 0))
        die("layer %d %s: no range", l, name);
    snprintf(full, sizeof full, "%s.r", as);
    w_floats(o, full, r, 2);
}

// A 4- or 2-bit matrix in blocks of 4 rows x 64 columns, and "<as>.f" with
// f = si * sw / so per row.
static void w_small(Out *o, const Safe *s, int l, const char *name, const char *as, int bits)
{
    char part[96], full[64];
    snprintf(part, sizeof part, "%s.weight", name);
    STensor t = get(s, "U8", LAYER, l, part);
    int rows = (int)t.dim[0], row = (int)t.dim[1], cols = row * (8 / bits), nblk = cols / 64;
    snprintf(part, sizeof part, "%s.weight_scale", name);
    STensor sw = get(s, "F32", LAYER, l, part);
    if (rows % 4 || cols % 64 || (int)sw.dim[0] != rows)
        die("layer %d %s: shape %d x %d", l, name, rows, cols);

    size_t bytes = bits == 4 ? 128 : 64;            // one block
    uint8_t *w = malloc((size_t)nblk * bytes);
    SmeTensor *e = entry(o, as, bits == 4 ? T_N4 : T_N2, rows, cols);
    for (int g = 0; g < rows / 4; g++) {
        memset(w, 0, (size_t)nblk * bytes);
        for (int r = 0; r < 4; r++) {
            const uint8_t *src = t.p + (size_t)(4 * g + r) * row;
            for (int c = 0; c < cols; c++) {
                uint8_t *block = w + (size_t)(c / 64) * bytes;
                int in = c % 64;
                if (bits == 4) {
                    int n = src[c / 2] >> (4 * (c % 2)) & 15;
                    int col = in % 32, at = col % 16;
                    block[64 * (in / 32) + 16 * (at / 4) + 4 * r + at % 4] |=
                        (uint8_t)(n << (col < 16 ? 0 : 4));
                } else {
                    int n = src[c / 4] >> (2 * (c % 4)) & 3;
                    int b = in / 16, g4 = in % 16 / 4, i = 4 * r + in % 4;
                    block[16 * g4 + i] |= (uint8_t)(n << (2 * b));
                }
            }
        }
        put(o, w, (size_t)nblk * bytes);
    }
    end_entry(o, e);
    free(w);

    float range[2], *f = malloc((size_t)rows * 4);
    ranges(o, s, l, name, as, range);
    for (int r = 0; r < rows; r++) {
        float scale;
        memcpy(&scale, sw.p + 4 * (size_t)r, 4);
        f[r] = range[0] * scale / range[1];
    }
    snprintf(full, sizeof full, "%s.f", as);
    w_floats(o, full, f, rows);
    free(f);
}

// an int8 matrix: rows as they are, then the row scales
static void w_bytes(Out *o, const Safe *s, int l, const char *name, const char *as)
{
    char part[96];
    snprintf(part, sizeof part, "%s.weight", name);
    STensor t = get(s, "I8", LAYER, l, part);
    snprintf(part, sizeof part, "%s.weight_scale", name);
    STensor sw = get(s, "F32", LAYER, l, part);
    if (sw.dim[0] != t.dim[0] || t.dim[1] % 64)
        die("layer %d %s: shape", l, name);
    SmeTensor *e = entry(o, as, T_I8, (uint32_t)t.dim[0], (uint32_t)t.dim[1]);
    put(o, t.p, t.size);
    put(o, sw.p, sw.size);
    end_entry(o, e);
    float range[2];
    ranges(o, s, l, name, as, range);
}

// the per-layer projection, BF16 -> int8 rows with one scale per row
static void w_projection(Out *o, const Safe *s)
{
    STensor t = get(s, "BF16", ONE, 0, LM "per_layer_model_projection.weight");
    int rows = (int)t.dim[0], cols = (int)t.dim[1];
    SmeTensor *e = entry(o, "ple_proj", T_I8, rows, cols);
    float *x = malloc((size_t)cols * 4), *scale = malloc((size_t)rows * 4);
    int8_t *q = malloc(cols);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++)
            x[c] = from_bf16(t.p + 2 * ((size_t)r * cols + c));
        scale[r] = k_quant_vec(x, cols, q);
        put(o, q, cols);
    }
    put(o, scale, (size_t)rows * 4);
    end_entry(o, e);
    free(x);
    free(q);
    free(scale);
}

// ---- the output list: 2 bits, one scale per row ----
typedef struct { STensor w, s; int width; } List;

static void list_row(void *from, int w, float *x)
{
    const List *l = from;
    const uint8_t *src = l->w.p + (size_t)w * (l->width / 4);
    float scale;
    memcpy(&scale, l->s.p + 4 * (size_t)w, 4);
    for (int c = 0; c < l->width; c++)
        x[c] = scale * (float)((src[c / 4] >> (2 * (c % 4)) & 3) - 2);
}

// rows in the order of k_n2_rows: byte i of piece p holds columns
// 64p + 16b + i, b = 0..3
static void w_list(Out *o, const List *l, int words)
{
    int width = l->width;
    SmeTensor *e = entry(o, "output", T_N2R, words, width);
    uint8_t *row = malloc(width / 4);
    for (int w = 0; w < words; w++) {
        const uint8_t *src = l->w.p + (size_t)w * (width / 4);
        memset(row, 0, width / 4);
        for (int c = 0; c < width; c++) {
            int n = src[c / 4] >> (2 * (c % 4)) & 3;
            row[16 * (c / 64) + c % 16] |= (uint8_t)(n << (2 * (c % 64 / 16)));
        }
        put(o, row, width / 4);
    }
    put(o, l->s.p, (size_t)words * 4);
    end_entry(o, e);
    free(row);
}

// ---- the whole file ----
static const struct { const char *from, *as; int bits, kv; } matrix[] = {   // in the order of use
    { "self_attn.q_proj", "attn_q", 4, 0 }, { "self_attn.k_proj", "attn_k", 4, 1 },
    { "self_attn.v_proj", "attn_v", 4, 1 }, { "self_attn.o_proj", "attn_output", 4, 0 },
    { "mlp.gate_proj", "ffn_gate", 0, 0 }, { "mlp.up_proj", "ffn_up", 0, 0 },
    { "mlp.down_proj", "ffn_down", 0, 0 }, { "per_layer_input_gate", "inp_gate", 8, 0 },
    { "per_layer_projection", "proj", 8, 0 } };
static const struct { const char *from, *as; int kv; } vector[] = {
    { "input_layernorm.weight", "attn_norm", 0 }, { "self_attn.q_norm.weight", "attn_q_norm", 0 },
    { "self_attn.k_norm.weight", "attn_k_norm", 1 },
    { "post_attention_layernorm.weight", "post_attention_norm", 0 },
    { "pre_feedforward_layernorm.weight", "ffn_norm", 0 },
    { "post_feedforward_layernorm.weight", "post_ffw_norm", 0 },
    { "post_per_layer_input_norm.weight", "post_norm", 0 },
    { "layer_scalar", "layer_output_scale", 0 } };

// SME_LAYERS=n (tests of the converter only): write only n layers, no output list
int sme_convert_phone(const char *source, const char *helper, const char *out)
{
    Safe s;
    Gguf a;
    safe_open(&s, source);
    gguf_open(&a, helper);

    SmeHead h = { .magic = SME_MAGIC };
    char name[160];
    int layers = 0, own = 0;
    for (;; layers++) {
        snprintf(name, sizeof name, LAYER, layers, "self_attn.q_proj.weight");
        if (layers >= 64 || !safe_has(&s, name))
            break;
        snprintf(name, sizeof name, LAYER, layers, "self_attn.k_norm.weight");
        own += safe_has(&s, name);
    }
    List list = { get(&s, "U8", ONE, 0, "lm_head.weight"),
                  get(&s, "F32", ONE, 0, "lm_head.weight_scale"), 0 };
    STensor emb = get(&s, "U8", ONE, 0, LM "embed_tokens.embedding_quantized");
    STensor emb_s = get(&s, "F32", ONE, 0, LM "embed_tokens.embedding_scale");
    STensor ple = get(&s, "U8", ONE, 0, LM "embed_tokens_per_layer.embedding_quantized");
    STensor ple_s = get(&s, "F32", ONE, 0, LM "embed_tokens_per_layer.embedding_scale");
    STensor gate = get(&s, "I8", LAYER, 0, "per_layer_input_gate.weight");

    // the fixed numbers of Gemma 4 E2B; the helper file has the same ones
    h.n_layer = layers;
    h.n_own = own;
    h.n_head = 8;
    h.n_vocab = (uint32_t)emb.dim[0];
    h.width = (uint32_t)emb.dim[1] * 4;
    h.n_ple = (uint32_t)gate.dim[0];
    h.window = (uint32_t)key_num(&a, "attention.sliding_window");
    h.eps = (float)key_num(&a, "attention.layer_norm_rms_epsilon");
    h.base_full = (float)key_num(&a, "rope.freq_base");
    h.base_sliding = (float)key_num(&a, "rope.freq_base_swa");
    h.softcap = 30.0f;
    h.d_full = 512;
    h.d_sliding = 256;
    uint64_t mask = 0;
    for (int l = 0; l < layers; l++) {
        uint64_t d = get(&s, "BF16", LAYER, l, "self_attn.q_norm.weight").dim[0];
        if (d != h.d_full && d != h.d_sliding)
            die("layer %d: key size", l);
        mask |= (uint64_t)(d == h.d_sliding) << l;
    }
    h.sliding_mask_lo = (uint32_t)mask;
    h.sliding_mask_hi = (uint32_t)(mask >> 32);
    h.a_layer = (uint32_t)key_num(&a, "block_count");
    h.a_width = (uint32_t)key_num(&a, "embedding_length");
    h.a_head = (uint32_t)key_num(&a, "attention.head_count");
    h.a_sliding_mask = (uint32_t)key_mask(&a, "attention.sliding_window_pattern");
    list.width = (int)h.width;
    if (h.width != 1536 || h.n_ple != 256 || own < 2 || key_num(&a, "attention.head_count_kv") != 1 ||
        list.w.dim[0] != h.n_vocab || list.w.dim[1] != h.width / 4 || list.s.dim[0] != h.n_vocab ||
        emb_s.dim[0] != h.n_vocab || ple.dim[0] != h.n_vocab ||
        ple.dim[1] != (uint64_t)layers * h.n_ple / 2 || ple_s.dim[0] != h.n_vocab ||
        ple_s.dim[1] != (uint64_t)layers)
        die("this model shape is not supported");
    h.emb_off = emb.off;
    h.ple_off = ple.off;
    h.gguf_size = s.size;
    char real[PATH_MAX];
    if (!realpath(source, real) || strlen(real) >= sizeof h.gguf)
        die("path of %s", source);
    strcpy(h.gguf, real);

    static Out o;
    w_begin(&o, out);
    put(&o, &h, sizeof h);
    const char *env = getenv("SME_LAYERS");
    int test = env != NULL;
    int nl = test ? atoi(env) : layers;

    w_f32(&o, &a, "rope_freqs.weight", "rope_freqs");      // the same for both models
    uint64_t tables[2] = { emb_s.off, ple_s.off };
    SmeTensor *t = entry(&o, "tables", T_RAW, 1, sizeof tables);
    put(&o, tables, sizeof tables);
    end_entry(&o, t);
    STensor x = get(&s, "BF16", ONE, 0, LM "per_layer_projection_norm.weight");
    w_bf16(&o, &x, "ple_norm");
    pad_to(&o, SME_ALIGN);
    w_projection(&o, &s);

    for (int l = 0; l < nl; l++) {
        pad_to(&o, SME_ALIGN);
        for (size_t i = 0; i < sizeof vector / sizeof *vector; i++) {
            if (vector[i].kv && l >= own)
                continue;
            char as[48];
            snprintf(as, sizeof as, "%d.%s", l, vector[i].as);
            x = get(&s, "BF16", LAYER, l, vector[i].from);
            w_bf16(&o, &x, as);
        }
        for (size_t i = 0; i < sizeof matrix / sizeof *matrix; i++) {
            if (matrix[i].kv && l >= own)
                continue;
            char as[48];
            snprintf(as, sizeof as, "%d.%s", l, matrix[i].as);
            int bits = matrix[i].bits;
            if (!bits)              // the feed-forward part: 4 bits, later 2
                bits = l < own ? 4 : 2;
            if (bits == 8)
                w_bytes(&o, &s, l, matrix[i].from, as);
            else
                w_small(&o, &s, l, matrix[i].from, as, bits);
        }
        fprintf(stderr, "layer %d\n", l);
    }
    x = get(&s, "BF16", ONE, 0, LM "norm.weight");
    w_bf16(&o, &x, "output_norm");
    if (!test) {
        pad_to(&o, SME_ALIGN);
        fprintf(stderr, "output list\n");
        w_list(&o, &list, h.n_vocab);
        pad_to(&o, SME_ALIGN);
        fprintf(stderr, "sketch of the output list\n");
        w_sketch(&o, h.width, h.n_vocab, list_row, &list);
    }

    w_helper(&o, &a, &h, test);
    w_end(&o, &h, helper, test);
    return 0;
}
