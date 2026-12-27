// A made-up model with experts, of the shape the engine wants, with random
// weights: a GGUF with the input word list and the experts, and the prepared
// file beside it. Small in words, layers and experts, so that the engine can be
// tested without the real model. About 170 MB.
#define _FILE_OFFSET_BITS 64
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "convert.h"
#include "kernels.h"
#include "moe.h"
#include "small_ling.h"

#define DIM 1536
#define NBLK (DIM / 32)
#define EBLK (SMALL_EXPERTS * 512 * 48)     // 32-value blocks of one kind of expert matrix

static uint32_t seed = 1;
static uint32_t r32(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 4;
}

static float rnd(void) { return (float)(r32() & 0xffffff) / (1 << 23) - 1.0f; }     // -1 .. 1

static Out o;

static SmeTensor *named(const char *name, int layer, int type, int rows, int cols)
{
    char full[64];
    if (layer < 0)
        snprintf(full, sizeof full, "%s", name);
    else
        snprintf(full, sizeof full, "%d.%s", layer, name);
    return entry(&o, full, type, rows, cols);
}

// a q4x4 or q8x4 matrix with scales around sc
static void mat(const char *name, int layer, int type, int rows, int cols, float sc)
{
    SmeTensor *t = named(name, layer, type, rows, cols);
    int nb = cols / 32, bytes = nb * (type == T_Q8 ? 128 : 64);
    uint8_t *w = malloc(bytes);
    float16 *s = malloc(nb * 8);
    for (int g = 0; g < rows / 4; g++) {
        for (int i = 0; i < bytes; i++) {
            w[i] = (uint8_t)(r32() >> 8);
            if (type == T_Q8 && w[i] == 128)
                w[i] = 0;
        }
        for (int i = 0; i < nb * 4; i++)
            s[i] = k_f32_to_f16(sc * (1 + 0.3f * rnd()) / (type == T_Q8 ? 16 : 1));
        put(&o, w, bytes);
        put(&o, s, nb * 8);
    }
    free(w);
    free(s);
    end_entry(&o, t);
}

static void floats(const char *name, int layer, int rows, int cols, float mid, float spread)
{
    SmeTensor *t = named(name, layer, T_F32, rows, cols);
    for (int i = 0; i < rows * cols; i++) {
        float x = mid + spread * rnd();
        put(&o, &x, 4);
    }
    end_entry(&o, t);
}

// Input word list, then the experts of the Q4 layers and of the Q4_1 layers
// (at[q41][gate, up, down]); layers of one kind share them.
static void gguf(const char *path, uint64_t at[2][3])
{
    FILE *g = fopen(path, "wb");
    if (!g) {
        perror(path);
        exit(1);
    }
    uint8_t row[NBLK * 18];
    for (int i = 0; i < SMALL_WORDS; i++) {
        for (int b = 0; b < NBLK; b++) {
            float16 s = k_f32_to_f16(0.05f);
            memcpy(row + 18 * b, &s, 2);
            for (int k = 0; k < 16; k++)
                row[18 * b + 2 + k] = (uint8_t)(r32() >> 7);
        }
        fwrite(row, 1, sizeof row, g);
    }
    for (int q = 0; q < 2; q++)
        for (int i = 0; i < 3; i++) {
            at[q][i] = ftello(g);
            int step = q ? 20 : 18;
            for (long b = 0; b < EBLK; b++) {
                float16 s = k_f32_to_f16(0.0015f + 0.0004f * rnd()), low = k_f32_to_f16(-0.012f);
                memcpy(row, &s, 2);
                if (q)
                    memcpy(row + 2, &low, 2);
                uint32_t x[4] = { r32() * 17u, r32() * 31u, r32() * 13u, r32() * 7u };
                memcpy(row + step - 16, x, 16);
                fwrite(row, 1, step, g);
            }
        }
    if (fclose(g))
        exit(1);
}

static void layer(const MoeHead *h, int l)
{
    floats("attn_norm", l, 1, DIM, 1, .2f);
    floats("ffn_norm", l, 1, DIM, 1, .2f);
    if (h->mla_mask >> l & 1) {
        mat("attn_q_a", l, T_Q8, 256, DIM, .02f);
        floats("attn_q_a_norm", l, 1, 256, 1, .1f);
        mat("attn_q_b", l, T_Q8, 3072, 256, .05f);
        mat("attn_kv_a_mqa", l, T_Q8, 576, DIM, .02f);
        floats("attn_kv_a_norm", l, 1, 512, 1, .1f);
        mat("attn_k_b", l, T_Q8, 8192, 128, .05f);
        mat("attn_v_b", l, T_Q8, 2048, 512, .02f);
        mat("attn_gate", l, T_Q8, 16, DIM, .01f);
        mat("attn_output", l, T_Q4, DIM, 2048, .008f);
        return;
    }
    floats("ssm_conv1d_q", l, 2048, 4, .2f, .3f);
    floats("ssm_conv1d_k", l, 2048, 4, .2f, .3f);
    floats("ssm_conv1d_v", l, 2048, 4, .2f, .3f);
    mat("attn_q", l, T_Q8, 2048, DIM, .02f);
    mat("attn_k", l, T_Q8, 2048, DIM, .02f);
    mat("attn_v", l, T_Q4, 2048, DIM, .004f);
    mat("ssm_f_a", l, T_Q8, 2048, DIM, .02f);
    floats("ssm_dt.bias", l, 1, 2048, -3, 1);
    floats("ssm_a", l, 1, 16, 1, .3f);
    floats("ssm_beta", l, 16, DIM, 0, .02f);
    mat("ssm_g_a", l, T_Q8, 2048, DIM, .02f);
    floats("ssm_norm", l, 1, 128, 1, .1f);
    mat("attn_output", l, T_Q4, DIM, 2048, .008f);
}

// layer 0 has plain matrices, the others a shared part and experts
static void feed_forward(MoeHead *h, int l, uint64_t at[2][3])
{
    if (!l) {
        mat("ffn_gate", l, T_Q4, 4608, DIM, .002f);
        mat("ffn_up", l, T_Q4, 4608, DIM, .004f);
        mat("ffn_down", l, T_Q4, DIM, 4608, .0005f);
        return;
    }
    floats("ffn_gate_inp", l, SMALL_EXPERTS, DIM, 0, .05f);
    floats("exp_probs_b.bias", l, 1, SMALL_EXPERTS, 0, .05f);
    mat("ffn_gate_shexp", l, T_Q8, 512, DIM, .02f);
    mat("ffn_up_shexp", l, T_Q8, 512, DIM, .02f);
    mat("ffn_down_shexp", l, T_Q8, DIM, 512, .004f);
    int q = l < 3;                              // both kinds of expert matrix
    static const char *const names[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    for (int i = 0; i < 3; i++) {
        h->exp_off[l][i] = at[q][i];
        h->exp_q41[l][i] = q;
        if (!q)
            continue;
        char name[48];
        snprintf(name, sizeof name, "%s.off", names[i]);
        SmeTensor *t = named(name, l, T_RAW, 1, EBLK * 2);
        float16 m = k_f32_to_f16(-0.012f + 8 * 0.0015f);
        for (long k = 0; k < EBLK; k++)
            put(&o, &m, 2);
        end_entry(&o, t);
    }
}

void small_ling(const char *sme, const char *source)
{
    static MoeHead h;
    memcpy(h.magic, MOE_MAGIC, 8);
    h.n_layer = SMALL_LAYERS, h.n_vocab = SMALL_WORDS, h.width = DIM, h.n_head = 16;
    h.kda_dim = 128, h.conv = 4, h.ff_dense = 4608;
    h.n_expert = SMALL_EXPERTS, h.n_used = 8, h.n_group = 8, h.n_group_used = 4;
    h.ff_expert = 512, h.ff_shared = 512, h.n_dense = 1;
    h.q_rank = 256, h.kv_rank = 512, h.rope_dim = 64, h.qk_dim = 192, h.v_dim = 128;
    h.eps = 1e-6f, h.gate_bound = -3, h.weight_scale = 1, h.rope_base = 10000;
    h.mla_mask = 1 << 1 | 1 << 4;
    uint64_t at[2][3];
    gguf(source, at);
    snprintf(h.gguf, sizeof h.gguf, "%s", source);
    FILE *g = fopen(source, "rb");
    fseeko(g, 0, SEEK_END);
    h.gguf_size = ftello(g);
    fclose(g);

    w_begin(&o, sme);
    put(&o, &h, sizeof h);
    for (int l = 0; l < SMALL_LAYERS; l++) {
        layer(&h, l);
        feed_forward(&h, l, at);
    }
    floats("output_norm", -1, 1, DIM, 1, .1f);
    mat("output", -1, T_Q8, SMALL_WORDS, DIM, .02f);
    h.table_off = pad_to(&o, 64);
    h.n_tensor = o.n;
    put(&o, o.tab, o.n * sizeof *o.tab);
    fseeko(o.f, 0, SEEK_SET);
    put(&o, &h, sizeof h);                      // again, now with the table
    if (fclose(o.f) || rename(o.tmp, o.path))
        exit(1);
}
