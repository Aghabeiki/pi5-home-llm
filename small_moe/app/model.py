"""The converted model file (gemma.sme): is it there, and where each layer lies.

The format is in engine/model.h (SmeHead and SmeTensor).
"""
import os
import struct

MAGIC = b"SMEG4v2\0"
HEAD = struct.Struct("<8s16I4f6Q")
TENSOR = struct.Struct("<48s4I2Q")


def inspect(path, gguf_size=None):
    """List of (offset, length) per layer, or None if the file cannot be used."""
    try:
        with open(path, "rb") as f:
            head = HEAD.unpack(f.read(HEAD.size))
            magic, n_tensor, n_layer = head[0], head[1], head[2]
            table_off, stored_gguf = head[21], head[26]
            if magic != MAGIC or not 0 < n_layer <= 64 or not 0 < n_tensor <= 4096:
                return None
            if gguf_size is not None and stored_gguf != gguf_size:
                return None
            f.seek(table_off)
            table = f.read(TENSOR.size * n_tensor)
        low, high = [None] * n_layer, [0] * n_layer
        for name, _, _, _, _, off, size in TENSOR.iter_unpack(table):
            layer = name.split(b".", 1)[0]
            if layer.isdigit() and int(layer) < n_layer:
                i = int(layer)
                low[i] = off if low[i] is None else min(low[i], off)
                high[i] = max(high[i], off + size)
        if any(v is None for v in low) or max(high) > os.path.getsize(path):
            return None
        return [(a, b - a) for a, b in zip(low, high)]
    except (OSError, struct.error):
        return None
