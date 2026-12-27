// GGUF (Q4_0 file of the model) -> prepared file of the model with experts.
// Every weight keeps its value, except Q5_0 and Q6_K, which become int8 with
// one scale per row and 32 columns. The experts and the input word list are not
// copied: the file says where they are in the GGUF.
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "convert.h"
#include "kernels.h"
#include "moe.h"
#include "tokenizer.h"

enum { G_Q4_1 = 3, G_Q5_0 = 6, G_Q8_0 = 8 };

// The 32 main directions of this model's final states, 32 x 1536 f16, put into
// the program like those of the other models (see convert.c).
__asm__(".pushsection .rodata\n"
        ".balign 16\n"
        ".global sme_basis_ling\n"
        "sme_basis_ling:\n"
        ".incbin \"basis_ling.bin\"\n"
        ".global sme_basis_ling_end\n"
        "sme_basis_ling_end:\n"
        ".popsection\n");
extern const uint8_t sme_basis_ling[], sme_basis_ling_end[];

static void put_tokenizer(Out *o, const Gguf *g)
{
    if (tok_pack_mem(g->map, g->size, o->f))
        die("tokenizer data");
}

static const GTensor *any(const Gguf *g, const char *name)
{
    for (int i = 0; i < g->nt; i++)
        if (!strcmp(g->t[i].name, name))
            return &g->t[i];
    die("tensor %s missing", name);
}

static void *room(size_t n)
{
    void *p = malloc(n);
    if (!p)
        die("no memory");
    return p;
}

// ---- GGUF block formats ----
static int block_bytes(int type)
{
    return type == G_Q4_0 ? 18 : type == G_Q4_1 ? 20 : type == G_Q5_0 ? 22 : 34;
}

static float half(const uint8_t *p)
{
    float16 h;
    memcpy(&h, p, 2);
    return k_f16_to_f32(h);
}

static void q5_0_block(const uint8_t *q, float *y)
{
    float d = half(q);
    uint32_t qh;
    memcpy(&qh, q + 2, 4);
    for (int i = 0; i < 16; i++) {
        int low = (q[6 + i] & 15) | (((qh >> i) << 4) & 16);
        int high = (q[6 + i] >> 4) | ((qh >> (i + 12)) & 16);
        y[i] = d * (low - 16);
        y[i + 16] = d * (high - 16);
    }
}

static void q6k_row(const uint8_t *block, float *y, int n)     // as convert.c
{
    for (int b = 0; b < n / 256; b++, block += 210) {
        const uint8_t *ql = block, *qh = block + 128;
        const int8_t *sc = (const int8_t *)block + 192;
        float d = half(block + 208);
        for (int m = 0; m < 2; m++, y += 128, ql += 64, qh += 32, sc += 8)
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = ((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32;
                int q2 = ((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * sc[is] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
    }
}

// ---- matrices ----
// Q4_0 or Q4_1 -> q4x4 (rows over all of a tensor's 2nd and 3rd size); the
// offsets of Q4_1 (m + 8d) are returned in off[rows/4][nblk][4]
static void w_nibbles(Out *o, const Gguf *g, const GTensor *s, const char *as, float16 *off)
{
    int cols = (int)s->ne[0], rows = (int)(s->ne[1] * s->ne[2]), nblk = cols / 32;
    int step = block_bytes(s->type);
    if (cols % 32 || rows % 4)
        die("%s: shape %d x %d", s->name, rows, cols);
    SmeTensor *t = entry(o, as, T_Q4, rows, cols);
    const uint8_t *src = tdata(g, s);
    uint8_t *w = room((size_t)nblk * 64);
    float16 *sw = room((size_t)nblk * 8);
    for (int g4 = 0; g4 < rows / 4; g4++) {
        for (int b = 0; b < nblk; b++)
            for (int r = 0; r < 4; r++) {
                const uint8_t *q = src + (size_t)step * ((size_t)(4 * g4 + r) * nblk + b);
                memcpy(&sw[4 * b + r], q, 2);
                for (int c = 0; c < 16; c++)
                    w[64 * b + 16 * (c / 4) + 4 * r + c % 4] = q[step - 16 + c] ^ 0x88;
                if (off)
                    off[(size_t)(g4 * nblk + b) * 4 + r] = k_f32_to_f16(half(q + 2) + 8 * half(q));
            }
        put(o, w, (size_t)nblk * 64);
        put(o, sw, (size_t)nblk * 8);
    }
    free(w);
    free(sw);
    end_entry(o, t);
}

// Q8_0 stays as it is; Q5_0 and Q6_K are rounded to int8
static void w_bytes(Out *o, const Gguf *g, const GTensor *s, const char *as)
{
    int cols = (int)s->ne[0], rows = (int)(s->ne[1] * s->ne[2]), nblk = cols / 32;
    if (cols % 32 || rows % 4 || (s->type == G_Q6_K && cols % 256))
        die("%s: shape %d x %d", s->name, rows, cols);
    SmeTensor *t = entry(o, as, T_Q8, rows, cols);
    const uint8_t *src = tdata(g, s);
    float *x = room((size_t)cols * 4);
    uint8_t *w = room((size_t)nblk * 128);
    float16 *sw = room((size_t)nblk * 8);
    size_t line = s->type == G_Q6_K ? (size_t)(cols / 256) * 210 : (size_t)nblk * block_bytes(s->type);
    for (int g4 = 0; g4 < rows / 4; g4++) {
        for (int r = 0; r < 4; r++) {
            const uint8_t *row = src + (size_t)(4 * g4 + r) * line;
            if (s->type == G_Q6_K)
                q6k_row(row, x, cols);
            for (int b = 0; b < nblk; b++) {
                int8_t q[32];
                float scale;
                if (s->type == G_Q8_0) {
                    memcpy(&sw[4 * b + r], row + 34 * b, 2);
                    memcpy(q, row + 34 * b + 2, 32);
                } else {
                    if (s->type == G_Q5_0)
                        q5_0_block(row + 22 * b, x + 32 * b);
                    scale = k_quant_vec(x + 32 * b, 32, q);
                    sw[4 * b + r] = k_f32_to_f16(scale);
                }
                for (int c = 0; c < 32; c++)
                    w[128 * b + 16 * (c / 4) + 4 * r + c % 4] = (uint8_t)q[c];
            }
        }
        put(o, w, (size_t)nblk * 128);
        put(o, sw, (size_t)nblk * 8);
    }
    free(x);
    free(w);
    free(sw);
    end_entry(o, t);
}

static void w_floats(Out *o, const Gguf *g, const GTensor *s, const char *as)
{
    size_t n = s->ne[0] * s->ne[1] * s->ne[2];
    uint32_t cols = (uint32_t)s->ne[0];
    SmeTensor *t = entry(o, as, T_F32, (uint32_t)(n / cols), cols);
    put(o, tdata(g, s), n * 4);
    end_entry(o, t);
}

static void w_tensor(Out *o, const Gguf *g, const GTensor *s, const char *as)
{
    if (s->type == G_F32) {
        w_floats(o, g, s, as);
    } else if (s->type == G_Q4_0) {
        w_nibbles(o, g, s, as, NULL);
    } else if (s->type == G_Q4_1) {
        size_t n = (size_t)(s->ne[1] * s->ne[2]) * (s->ne[0] / 32);
        float16 *off = room(n * 2);
        w_nibbles(o, g, s, as, off);
        char name[64];
        snprintf(name, sizeof name, "%.40s.off", as);
        SmeTensor *t = entry(o, name, T_RAW, 1, (uint32_t)(n * 2));
        put(o, off, n * 2);
        end_entry(o, t);
        free(off);
    } else if (s->type == G_Q8_0 || s->type == G_Q5_0 || s->type == G_Q6_K) {
        w_bytes(o, g, s, as);
    } else {
        die("%s: type %d is not known", s->name, s->type);
    }
}

// only the offsets of an expert matrix in Q4_1: [experts][rows/4][nblk][4]
static void w_expert_offsets(Out *o, const Gguf *g, const GTensor *s, const char *as)
{
    size_t n = (size_t)(s->ne[1] * s->ne[2]) * (s->ne[0] / 32);
    const uint8_t *src = tdata(g, s);
    float16 *off = room(n * 2);
    int nblk = (int)s->ne[0] / 32;
    size_t rows = s->ne[1] * s->ne[2];
    for (size_t row = 0; row < rows; row++)
        for (int b = 0; b < nblk; b++) {
            const uint8_t *q = src + 20 * (row * nblk + b);
            off[(row / 4 * nblk + b) * 4 + row % 4] = k_f32_to_f16(half(q + 2) + 8 * half(q));
        }
    SmeTensor *t = entry(o, as, T_RAW, (uint32_t)s->ne[2], (uint32_t)(n * 2 / s->ne[2]));
    put(o, off, n * 2);
    end_entry(o, t);
    free(off);
}

// ---- the sketch of the output list ----
typedef struct { const uint8_t *src; int type, cols; size_t line; } ListRows;

// one row of the output list as the engine has it: int8 with a scale per 32
static void list_row(void *from, int w, float *x)
{
    const ListRows *r = from;
    const uint8_t *row = r->src + (size_t)w * r->line;
    if (r->type == G_Q6_K)
        q6k_row(row, x, r->cols);
    for (int b = 0; b < r->cols / 32; b++) {
        float *y = x + 32 * b, scale;
        int8_t q[32];
        if (r->type == G_Q8_0) {
            scale = half(row + 34 * b);
            memcpy(q, row + 34 * b + 2, 32);
        } else {
            if (r->type == G_Q5_0)
                q5_0_block(row + 22 * b, y);
            scale = k_f16_to_f32(k_f32_to_f16(k_quant_vec(y, 32, q)));
        }
        for (int c = 0; c < 32; c++)
            y[c] = scale * q[c];
    }
}

static void w_list_sketch(Out *o, const Gguf *g, const GTensor *s)
{
    if (sme_basis_ling_end - sme_basis_ling != 32 * 1536 * 2)
        die("the basis file has another shape");
    int cols = (int)s->ne[0];
    size_t line = s->type == G_Q6_K ? (size_t)(cols / 256) * 210
                                    : (size_t)(cols / 32) * block_bytes(s->type);
    ListRows r = { tdata(g, s), s->type, cols, line };
    w_sketch_basis(o, cols, (int)s->ne[1], sme_basis_ling, list_row, &r);
}

// which layers look at all words: those with a key head
static uint64_t mla_layers(const Gguf *g, int n_layer)
{
    const char *want = "attention.head_count_kv";
    for (int i = 0; i < g->nk; i++) {
        const char *dot = strchr(g->k[i].key, '.');
        if (!dot || strcmp(dot + 1, want) || g->k[i].type != 9)
            continue;
        const uint8_t *v = g->k[i].val;
        uint32_t et, x;
        uint64_t n, mask = 0;
        memcpy(&et, v, 4);
        memcpy(&n, v + 4, 8);
        if ((et != 4 && et != 5) || n != (uint64_t)n_layer)
            break;
        for (int l = 0; l < n_layer; l++) {
            memcpy(&x, v + 12 + 4 * l, 4);
            mask |= (uint64_t)(x != 0) << l;
        }
        return mask;
    }
    die("key %s missing or of another form", want);
}

// a yes/no key (key_num reads numbers only)
static int key_flag(const Gguf *g, const char *name)
{
    for (int i = 0; i < g->nk; i++) {
        const char *dot = strchr(g->k[i].key, '.');
        if (dot && !strcmp(dot + 1, name) && g->k[i].type == 7)
            return g->k[i].val[0] != 0;
    }
    return 0;
}

static void read_shape(const Gguf *g, MoeHead *h)
{
    h->n_layer = (uint32_t)key_num(g, "block_count");
    h->width = (uint32_t)key_num(g, "embedding_length");
    h->n_head = (uint32_t)key_num(g, "attention.head_count");
    h->kda_dim = (uint32_t)key_num(g, "kda.head_dim");
    h->conv = (uint32_t)key_num(g, "ssm.conv_kernel");
    h->ff_dense = (uint32_t)key_num(g, "feed_forward_length");
    h->n_expert = (uint32_t)key_num(g, "expert_count");
    h->n_used = (uint32_t)key_num(g, "expert_used_count");
    h->n_group = (uint32_t)key_num(g, "expert_group_count");
    h->n_group_used = (uint32_t)key_num(g, "expert_group_used_count");
    h->ff_expert = (uint32_t)key_num(g, "expert_feed_forward_length");
    h->ff_shared = (uint32_t)key_num(g, "expert_shared_feed_forward_length");
    h->n_dense = (uint32_t)key_num(g, "leading_dense_block_count");
    h->q_rank = (uint32_t)key_num(g, "attention.q_lora_rank");
    h->kv_rank = (uint32_t)key_num(g, "attention.kv_lora_rank");
    h->rope_dim = (uint32_t)key_num(g, "rope.dimension_count");
    h->qk_dim = (uint32_t)key_num(g, "attention.key_length_mla");
    h->v_dim = (uint32_t)key_num(g, "attention.value_length_mla");
    h->eps = (float)key_num(g, "attention.layer_norm_rms_epsilon");
    h->gate_bound = (float)key_num(g, "kda.gate_lower_bound");
    h->weight_scale = (float)key_num(g, "expert_weights_scale");
    h->rope_base = (float)key_num(g, "rope.freq_base");
    // the engine is written for this shape of the model
    if (h->n_layer > MOE_LAYERS || h->width % 32 || h->kda_dim != 128 || h->conv != 4 ||
        h->n_head != 16 || h->ff_expert != 512 || h->width != 1536 || h->n_used > 16 ||
        h->n_group == 0 || h->n_expert % h->n_group || h->n_expert > 256 ||
        key_num(g, "expert_gating_func") != 2 || !key_flag(g, "expert_weights_norm"))
        die("this model shape is not supported");
    h->mla_mask = mla_layers(g, h->n_layer);
}

static const char *const kda_part[] = {
    "ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v", "attn_q", "attn_k", "attn_v",
    "ssm_f_a", "ssm_dt.bias", "ssm_a", "ssm_beta", "ssm_g_a", "ssm_norm", "attn_output", NULL };
static const char *const mla_part[] = {
    "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_k_b",
    "attn_v_b", "attn_gate", "attn_output", NULL };
static const char *const dense_part[] = { "ffn_gate", "ffn_up", "ffn_down", NULL };
static const char *const sparse_part[] = {
    "ffn_gate_inp", "exp_probs_b.bias", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", NULL };
static const char *const expert_part[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };

// "ssm_a" and "*.bias" have no ".weight"
static const GTensor *part_of(const Gguf *g, int l, const char *part)
{
    char name[96];
    const char *end = strstr(part, ".bias") || !strcmp(part, "ssm_a") ? "" : ".weight";
    snprintf(name, sizeof name, "blk.%d.%s%s", l, part, end);
    return any(g, name);
}

static void w_parts(Out *o, const Gguf *g, int l, const char *const *part)
{
    for (; *part; part++) {
        char as[48];
        snprintf(as, sizeof as, "%d.%s", l, *part);
        w_tensor(o, g, part_of(g, l, *part), as);
    }
}

static void expert_places(Out *o, const Gguf *g, MoeHead *h, int l)
{
    for (int i = 0; i < 3; i++) {
        const GTensor *s = part_of(g, l, expert_part[i]);
        uint32_t cols = i < 2 ? h->width : h->ff_expert, rows = i < 2 ? h->ff_expert : h->width;
        if (s->ne[0] != cols || s->ne[1] != rows || s->ne[2] != h->n_expert ||
            (s->type != G_Q4_0 && s->type != G_Q4_1))
            die("%s: another shape or type", s->name);
        h->exp_off[l][i] = g->data + s->off;
        h->exp_q41[l][i] = s->type == G_Q4_1;
        if (h->exp_q41[l][i]) {
            char as[48];
            snprintf(as, sizeof as, "%d.%s.off", l, expert_part[i]);
            w_expert_offsets(o, g, s, as);
        }
    }
}

int moe_convert(const char *gguf, const char *out)
{
    Gguf g;
    gguf_open(&g, gguf);
    static Out o;
    memset(&o, 0, sizeof o);
    w_begin(&o, out);

    static MoeHead h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, MOE_MAGIC, 8);
    read_shape(&g, &h);
    const GTensor *emb = find(&g, "token_embd.weight", G_Q4_0);
    h.n_vocab = (uint32_t)emb->ne[1];
    h.emb_off = g.data + emb->off;
    h.gguf_size = g.size;
    char real[PATH_MAX];
    if (!realpath(gguf, real) || strlen(real) >= sizeof h.gguf)
        die("path of %s", gguf);
    strcpy(h.gguf, real);
    put(&o, &h, sizeof h);

    for (int l = 0; l < (int)h.n_layer; l++) {
        pad_to(&o, SME_ALIGN);
        const char *const norms[] = { "attn_norm", "ffn_norm", NULL };
        w_parts(&o, &g, l, norms);
        w_parts(&o, &g, l, h.mla_mask >> l & 1 ? mla_part : kda_part);
        if (l < (int)h.n_dense) {
            w_parts(&o, &g, l, dense_part);
        } else {
            w_parts(&o, &g, l, sparse_part);
            expert_places(&o, &g, &h, l);
        }
        fprintf(stderr, "layer %d\n", l);
    }
    pad_to(&o, SME_ALIGN);
    w_tensor(&o, &g, any(&g, "output_norm.weight"), "output_norm");
    fprintf(stderr, "output list\n");
    w_tensor(&o, &g, any(&g, "output.weight"), "output");
    fprintf(stderr, "sketch of the output list\n");
    w_list_sketch(&o, &g, any(&g, "output.weight"));

    h.tok_off = pad_to(&o, SME_ALIGN);
    put_tokenizer(&o, &g);
    h.tok_size = (uint64_t)ftello(o.f) - h.tok_off;
    h.table_off = pad_to(&o, 64);
    h.n_tensor = o.n;
    put(&o, o.tab, o.n * sizeof *o.tab);
    if (fseeko(o.f, 0, SEEK_SET))
        die("seek");
    put(&o, &h, sizeof h);
    if (fflush(o.f) || fsync(fileno(o.f)) || fclose(o.f) || rename(o.tmp, o.path))
        die("%s: %s", o.path, strerror(errno));
    munmap((void *)g.map, g.size);
    free(g.t);
    free(g.k);
    return 0;
}
