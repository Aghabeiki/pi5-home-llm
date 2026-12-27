#!/usr/bin/env python3
"""Write small_moe/engine/unicode_tab.h: which code points are letters, numbers or spaces.

The tables must be llama.cpp's own, or words are split in other places than the model learned.
    python3 tools/make_unicode_tab.py <llama.cpp>/src/unicode-data.cpp
"""
import os
import re
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "small_moe", "engine", "unicode_tab.h")


def block(text, name):
    at = text.index(name + " = {")
    return text[at:text.index("};", at)]


def kind(flags):
    """0 = neither, 1 = letter, 2 = number. A number with a case mark is neither there."""
    flags &= 0x06ff                     # the categories, lower case, upper case
    return 1 if flags in (0x4, 0x204, 0x404) else 2 if flags == 0x2 else 0


def ranges(pairs):
    """(first code point, kind) where the kind changes, from 128 on: ASCII is done in the code."""
    out = []
    for (first, flags), (after, _) in zip(pairs, pairs[1:]):
        if after <= 128:
            continue
        first, k = max(first, 128), kind(flags)
        if not out or out[-1][1] != k:
            out.append((first, k))
    out.append((pairs[-1][0], 0))
    return out


def rows(values):
    return "".join("    " + " ".join(values[i:i + 8]) + "\n" for i in range(0, len(values), 8))


def main(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    pairs = [(int(a, 16), int(b, 16)) for a, b in
             re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", block(text, "unicode_ranges_flags"))]
    spaces = sorted(int(v, 16) for v in re.findall(r"0x([0-9A-F]+)", block(text, "unicode_set_whitespace")))
    spaces = [c for c in spaces if c >= 128]
    table = ranges(pairs)
    with open(OUT, "w") as f:
        f.write("/* Made by tools/make_unicode_tab.py from llama.cpp's unicode-data.cpp: do not edit.\n"
                " * uni_ranges: (first code point << 2 | kind); kind 0 = neither, 1 = letter, 2 = number.\n"
                " * A range ends where the next begins. uni_spaces: the spaces outside ASCII. */\n")
        f.write("static const uint32_t uni_ranges[%d] = {\n" % len(table))
        f.write(rows(["0x%06x," % (c << 2 | k) for c, k in table]))
        f.write("};\nstatic const uint16_t uni_spaces[%d] = {\n" % len(spaces))
        f.write(rows(["0x%04x," % c for c in spaces]))
        f.write("};\n")
    print("%d ranges, %d spaces" % (len(table), len(spaces)))


if __name__ == "__main__":
    main(sys.argv[1])
