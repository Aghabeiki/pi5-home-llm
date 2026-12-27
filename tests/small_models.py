"""Small made-up source files of the three kinds "sme convert" reads.

Gemma: a GGUF and a helper GGUF. The phone version of Gemma: safetensors and the
helper. The model with experts: one GGUF. The names, shapes and number formats
are those of the real files, the numbers are random, and there are only a few
layers and 512 words, so that a source takes a few MB.
"""
import json
import math
import random
import struct

F32, F16, Q4_0, Q4_1, Q5_0, Q8_0, Q6_K = 0, 1, 2, 3, 6, 8, 14
WIDTH = 1536                    # the converters write a sketch for this width only
VOCAB = 512
LAYERS = 3                      # sliding, full, and one that shares the first one's keys
OWN = 2
FULL = (False, True, False)     # which layers look at all words
A_WIDTH, A_HEAD = 256, 4        # the helper
LM = "model.language_model."


class Numbers:
    """Random bytes in the number formats; the same on every run."""

    def __init__(self, seed=7):
        self.r = random.Random(seed)

    def bytes(self, n):
        return self.r.getrandbits(8 * n).to_bytes(n, "little") if n else b""

    def repeated(self, block, count):
        """count blocks made by block(), drawn from 61 different ones."""
        some = [block() for _ in range(min(count, 61))]
        every = b"".join(some)
        return (every * (count // len(some) + 1))[:count * len(some[0])]

    def blocks(self, kind, rows, cols):
        """A matrix of GGUF blocks."""
        step = struct.pack("<e", 1 / (4.6 * math.sqrt(cols)))
        if kind == Q4_0:
            return self.repeated(lambda: step + self.bytes(16), rows * cols // 32)
        if kind == Q4_1:
            return self.repeated(lambda: step + step + self.bytes(16), rows * cols // 32)
        if kind == Q5_0:
            return self.repeated(lambda: step + self.bytes(20), rows * cols // 32)
        if kind == Q8_0:
            return self.repeated(lambda: step + self.bytes(32), rows * cols // 32)
        assert kind == Q6_K
        return self.repeated(lambda: self.bytes(208) + struct.pack("<e", 1e-5), rows * cols // 256)

    def floats(self, n, value=None):
        if value is not None:
            return struct.pack("<f", value) * n
        return self.repeated(lambda: struct.pack("<f", math.exp(self.r.gauss(0, .2))), n)


def tensor(name, kind, rows, cols, data, count=None):
    """One GGUF tensor; count: the third size, of the experts."""
    shape = [cols] if rows == 1 else [cols, rows]
    return name, kind, shape + ([count] if count else []), data


# ---- writing a GGUF ----
def _string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _value(v):
    """(type, bytes) of a key: int, float, bool, str or a list of one of them."""
    if isinstance(v, bool):
        return 7, struct.pack("<B", v)
    if isinstance(v, int):
        return 4, struct.pack("<I", v)
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, str):
        return 8, _string(v)
    each = [_value(x) for x in v]
    kind = each[0][0]
    if all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        kind, each = 5, [(5, struct.pack("<i", x)) for x in v]
    return 9, struct.pack("<IQ", kind, len(v)) + b"".join(b for _, b in each)


def write_gguf(path, keys, tensors):
    head, data = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(keys))], []
    for name, v in keys.items():
        kind, b = _value(v)
        head.append(_string(name) + struct.pack("<I", kind) + b)
    at = 0
    for name, kind, shape, b in tensors:
        head.append(_string(name) + struct.pack("<I%dQIQ" % len(shape), len(shape), *shape, kind, at))
        data.append(b + bytes(-len(b) % 32))
        at += len(data[-1])
    head = b"".join(head)
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32) + b"".join(data))


# ---- the word list and its splitting ----
def _byte_letters():
    """The letter that stands for each byte in the word lists of GPT-2 kind."""
    plain = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    out, extra = [], 0
    for b in range(256):
        out.append(chr(b) if b in plain else chr(256 + extra))
        extra += b not in plain
    return out


def tokenizer_keys(byte_letters):
    """byte_letters: the kind of the model with experts, else that of Gemma."""
    words = ["<pad>", "<eos>", "<bos>", "<turn|>"]
    if byte_letters:
        words += _byte_letters() + ["ab"]
    else:
        words += ["<0x%02X>" % b for b in range(256)] + ["a", "b", "ab"]
    words += ["word%d" % i for i in range(VOCAB - len(words))]
    kinds = [3, 3, 3, 3] + [1] * (VOCAB - 4)
    return {"tokenizer.ggml.model": "gpt2" if byte_letters else "gemma4",
            "tokenizer.ggml.pre": "bailingmoe" if byte_letters else "default",
            "tokenizer.ggml.tokens": words, "tokenizer.ggml.token_type": kinds,
            "tokenizer.ggml.merges": ["a b"], "tokenizer.ggml.bos_token_id": 2,
            "tokenizer.ggml.eos_token_id": 1}


# ---- Gemma: GGUF ----
def _shape_keys(prefix, layers, width, head, full):
    return {prefix + ".block_count": layers, prefix + ".embedding_length": width,
            prefix + ".attention.head_count": head, prefix + ".attention.head_count_kv": 1,
            prefix + ".attention.sliding_window": 512,
            prefix + ".attention.sliding_window_pattern": [not f for f in full],
            prefix + ".attention.layer_norm_rms_epsilon": 1e-6,
            prefix + ".rope.freq_base": 1e6, prefix + ".rope.freq_base_swa": 1e4}


def gemma_gguf(path, heads=8, n_ple=256, full=FULL, own=OWN, ff=64):
    x, layers = Numbers(1), len(full)
    keys = {"general.architecture": "gemma4"}
    keys.update(_shape_keys("gemma4", layers, WIDTH, heads, full))
    keys.update({"gemma4.embedding_length_per_layer_input": n_ple,
                 "gemma4.attention.shared_kv_layers": layers - own,
                 "gemma4.attention.key_length": 512, "gemma4.attention.key_length_swa": 256,
                 "gemma4.final_logit_softcapping": 30.0})
    keys.update(tokenizer_keys(False))
    t = []

    def f32(name, n, value=None):
        t.append(tensor(name, F32, 1, n, x.floats(n, value)))

    def q4(name, rows, cols):
        t.append(tensor(name, Q4_0, rows, cols, x.blocks(Q4_0, rows, cols)))

    f32("rope_freqs.weight", 256, 1.0)
    f32("per_layer_proj_norm.weight", n_ple, 1.0)
    t.append(tensor("per_layer_model_proj.weight", F16, layers * n_ple, WIDTH,
                    x.repeated(lambda: struct.pack("<e", x.r.uniform(-.1, .1)), layers * n_ple * WIDTH)))
    for i, name, rows in (("token_embd.weight", WIDTH, VOCAB),
                          ("per_layer_token_embd.weight", layers * n_ple, VOCAB)):
        t.append(tensor(i, Q6_K, rows, name, x.blocks(Q6_K, rows, name)))
    for l in range(layers):
        p, d = "blk.%d." % l, 512 if full[l] else 256
        for part in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm", "post_norm"):
            f32(p + part + ".weight", WIDTH, .5)
        f32(p + "attn_q_norm.weight", d, .1)
        f32(p + "layer_output_scale.weight", 1, 1.0)
        q4(p + "attn_q.weight", heads * d, WIDTH)
        if l < own:
            f32(p + "attn_k_norm.weight", d, 1.0)
            q4(p + "attn_k.weight", d, WIDTH)
            q4(p + "attn_v.weight", d, WIDTH)
        q4(p + "attn_output.weight", WIDTH, heads * d)
        q4(p + "ffn_gate.weight", ff, WIDTH)
        q4(p + "ffn_up.weight", ff, WIDTH)
        q4(p + "ffn_down.weight", WIDTH, ff)
        q4(p + "inp_gate.weight", n_ple, WIDTH)
        q4(p + "proj.weight", WIDTH, n_ple)
    f32("output_norm.weight", WIDTH, 1.0)
    write_gguf(path, keys, t)


def helper_gguf(path, layers=1, d=256):
    """The helper of either Gemma. d: keys of one head (small only for tests of the converter)."""
    x = Numbers(2)
    keys = {"general.architecture": "gemma4-assistant"}
    keys.update(_shape_keys("gemma4", layers, A_WIDTH, A_HEAD, [False] * min(layers, 64)))
    keys["gemma4.embedding_length_out"] = WIDTH
    keys.update(tokenizer_keys(False))
    t = []

    def f32(name, n, value):
        t.append(tensor(name, F32, 1, n, x.floats(n, value)))

    def q4(name, rows, cols):
        t.append(tensor(name, Q4_0, rows, cols, x.blocks(Q4_0, rows, cols)))

    f32("rope_freqs.weight", 256, 1.0)
    q4("nextn.pre_projection.weight", A_WIDTH, 2 * WIDTH)
    ff = 64
    for l in range(layers):
        p = "blk.%d." % l
        for part in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            f32(p + part + ".weight", A_WIDTH, .5)
        f32(p + "attn_q_norm.weight", d, .1)
        f32(p + "layer_output_scale.weight", 1, 1.0)
        q4(p + "attn_q.weight", A_HEAD * d, A_WIDTH)
        q4(p + "attn_output.weight", A_WIDTH, A_HEAD * d)
        q4(p + "ffn_gate.weight", ff, A_WIDTH)
        q4(p + "ffn_up.weight", ff, A_WIDTH)
        q4(p + "ffn_down.weight", A_WIDTH, ff)
    f32("output_norm.weight", A_WIDTH, 1.0)
    q4("nextn.post_projection.weight", WIDTH, A_WIDTH)
    q4("token_embd.weight", VOCAB, A_WIDTH)
    write_gguf(path, keys, t)


# ---- the phone version: safetensors ----
def phone_safetensors(path):
    x, head, data = Numbers(3), {}, []

    def add(name, kind, shape, b):
        at = sum(map(len, data))
        head[name] = {"dtype": kind, "shape": shape, "data_offsets": [at, at + len(b)]}
        data.append(b)

    def bf16(name, shape, value):
        add(name, "BF16", shape, struct.pack("<f", value)[2:] * math.prod(shape))

    def scales(name, shape, value):
        add(name, "F32", shape, x.floats(math.prod(shape), value))

    def matrix(name, kind, rows, cols, bits, si, so):
        add(name + ".weight", kind, [rows, cols * bits // 8], x.bytes(rows * cols * bits // 8))
        scales(name + ".weight_scale", [rows], 1 / (20 * math.sqrt(cols)))
        scales(name + ".input_activation_scale", [], si)
        scales(name + ".output_activation_scale", [], so)

    n_ple, ff = 256, 64
    add("lm_head.weight", "U8", [VOCAB, WIDTH // 4], x.bytes(VOCAB * WIDTH // 4))
    scales("lm_head.weight_scale", [VOCAB], 1 / math.sqrt(WIDTH))
    add(LM + "embed_tokens.embedding_quantized", "U8", [VOCAB, WIDTH // 4], x.bytes(VOCAB * WIDTH // 4))
    scales(LM + "embed_tokens.embedding_scale", [VOCAB], .02)
    add(LM + "embed_tokens_per_layer.embedding_quantized", "U8", [VOCAB, LAYERS * n_ple // 2],
        x.bytes(VOCAB * LAYERS * n_ple // 2))
    scales(LM + "embed_tokens_per_layer.embedding_scale", [VOCAB, LAYERS], .02)
    bf16(LM + "per_layer_model_projection.weight", [LAYERS * n_ple, WIDTH], 1 / 64)
    bf16(LM + "per_layer_projection_norm.weight", [n_ple], 1.0)
    bf16(LM + "norm.weight", [WIDTH], 1.0)
    for l in range(LAYERS):
        p, d = LM + "layers.%d." % l, 512 if FULL[l] else 256
        for part in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm", "post_per_layer_input_norm"):
            bf16(p + part + ".weight", [WIDTH], .5)
        bf16(p + "self_attn.q_norm.weight", [d], .125)
        bf16(p + "layer_scalar", [1], 1.0)
        matrix(p + "self_attn.q_proj", "U8", 8 * d, WIDTH, 4, .05, .05)
        if l < OWN:
            bf16(p + "self_attn.k_norm.weight", [d], 1.0)
            matrix(p + "self_attn.k_proj", "U8", d, WIDTH, 4, .05, .05)
            matrix(p + "self_attn.v_proj", "U8", d, WIDTH, 4, .05, .05)
        matrix(p + "self_attn.o_proj", "U8", WIDTH, 8 * d, 4, .05, .03)
        bits = 4 if l < OWN else 2
        matrix(p + "mlp.gate_proj", "U8", ff, WIDTH, bits, .05, .04)
        matrix(p + "mlp.up_proj", "U8", ff, WIDTH, bits, .05, .04)
        matrix(p + "mlp.down_proj", "U8", WIDTH, ff, bits, .05, .03)
        matrix(p + "per_layer_input_gate", "I8", n_ple, WIDTH, 8, .05, .05)
        matrix(p + "per_layer_projection", "I8", WIDTH, n_ple, 8, .05, .05)
    text = json.dumps(head, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(data))


# ---- the model with experts: GGUF ----
def ling_gguf(path):
    """Two layers: one with linear attention and a plain feed forward part, one
    with attention over all words and experts. Each GGUF number format is used."""
    x, a = Numbers(4), "bailingmoe3."
    keys = {"general.architecture": "bailingmoe3"}
    keys.update({a + k: v for k, v in {
        "block_count": 2, "embedding_length": WIDTH, "attention.head_count": 16,
        "attention.head_count_kv": [0, 1], "kda.head_dim": 128, "ssm.conv_kernel": 4,
        "feed_forward_length": 64, "expert_count": 4, "expert_used_count": 2,
        "expert_group_count": 2, "expert_group_used_count": 1, "expert_feed_forward_length": 512,
        "expert_shared_feed_forward_length": 512, "leading_dense_block_count": 1,
        "attention.q_lora_rank": 256, "attention.kv_lora_rank": 512, "rope.dimension_count": 64,
        "attention.key_length_mla": 192, "attention.value_length_mla": 128,
        "attention.layer_norm_rms_epsilon": 1e-6, "kda.gate_lower_bound": .1,
        "expert_weights_scale": 2.0, "rope.freq_base": 1e4, "expert_gating_func": 2,
        "expert_weights_norm": True}.items()})
    keys.update(tokenizer_keys(True))
    t = []

    def f32(name, rows, cols, value=None):
        t.append(tensor(name, F32, rows, cols, x.floats(rows * cols, value)))

    def q(name, rows, cols, kind=Q4_0, count=None):
        t.append(tensor(name, kind, rows, cols, x.blocks(kind, rows * (count or 1), cols), count))

    q("token_embd.weight", VOCAB, WIDTH)
    q("output.weight", VOCAB, WIDTH, Q6_K)
    f32("output_norm.weight", 1, WIDTH, 1.0)
    inner = 2048
    for l in range(2):
        f32("blk.%d.attn_norm.weight" % l, 1, WIDTH, .5)
        f32("blk.%d.ffn_norm.weight" % l, 1, WIDTH, .5)
    p = "blk.0."
    for part in ("ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"):
        f32(p + part + ".weight", inner, 4, .1)
    q(p + "attn_q.weight", inner, WIDTH)
    q(p + "attn_k.weight", inner, WIDTH, Q8_0)
    q(p + "attn_v.weight", inner, WIDTH, Q5_0)
    q(p + "ssm_f_a.weight", inner, WIDTH)
    f32(p + "ssm_dt.bias", 1, inner, .1)
    f32(p + "ssm_a", 1, 16, .5)
    f32(p + "ssm_beta.weight", 16, WIDTH, .001)
    q(p + "ssm_g_a.weight", inner, WIDTH)
    f32(p + "ssm_norm.weight", 1, 128, 1.0)
    q(p + "attn_output.weight", WIDTH, inner)
    q(p + "ffn_gate.weight", 64, WIDTH)
    q(p + "ffn_up.weight", 64, WIDTH)
    q(p + "ffn_down.weight", WIDTH, 64)
    p = "blk.1."
    q(p + "attn_q_a.weight", 256, WIDTH)
    f32(p + "attn_q_a_norm.weight", 1, 256, 1.0)
    q(p + "attn_q_b.weight", 16 * 192, 256)
    q(p + "attn_kv_a_mqa.weight", 576, WIDTH)
    f32(p + "attn_kv_a_norm.weight", 1, 512, 1.0)
    q(p + "attn_k_b.weight", 16 * 512, 128)
    q(p + "attn_v_b.weight", 16 * 128, 512)
    q(p + "attn_gate.weight", 16, WIDTH)
    q(p + "attn_output.weight", WIDTH, 16 * 128)
    f32(p + "ffn_gate_inp.weight", 4, WIDTH)
    f32(p + "exp_probs_b.bias", 1, 4, .0)
    q(p + "ffn_gate_shexp.weight", 512, WIDTH)
    q(p + "ffn_up_shexp.weight", 512, WIDTH)
    q(p + "ffn_down_shexp.weight", WIDTH, 512)
    q(p + "ffn_gate_exps.weight", 512, WIDTH, Q4_0, 4)
    q(p + "ffn_up_exps.weight", 512, WIDTH, Q4_1, 4)
    q(p + "ffn_down_exps.weight", WIDTH, 512, Q4_0, 4)
    write_gguf(path, keys, t)
