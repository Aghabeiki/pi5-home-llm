"""Make a word list: the numbers of the words the model may write.

    python3 wordlist.py model.gguf list.txt --scripts latin,arabic [--words extra.txt]

The writing systems are those found in the model's own word table, named after
the Unicode names of their letters. Kept in every list: special and byte words,
digits, signs, emoji and plain A-Z (code and tool calls are written with them),
and every word whose letters belong to the chosen writing systems. The model
can still write anything through the byte words.
"""
import argparse
import functools
import os
import struct
import sys
import unicodedata

SPECIAL_TYPES = (2, 3, 4, 6)    # unknown, control, user defined, byte
OTHER = "other"
SMALL = 100                     # writing systems with fewer words than this go under "Other"
# first word of a Unicode name -> the writing system it belongs to
JOINED = {"cjk": "han", "ideographic": "han", "hiragana": "kana", "katakana": "kana",
          "katakana-hiragana": "kana", "hentaigana": "kana"}
NICE = {"kana": "Hiragana/Katakana", "nko": "N’Ko", "ol": "Ol Chiki", "new": "New Tai Lue",
        "meetei": "Meetei Mayek", "canadian": "Canadian syllabics", "phags-pa": "Phags-pa"}
# Letters that are signs here, not part of a writing system: modifier letters,
# accents, the ordinal and micro signs, letter-like symbols, mathematical letters.
SIGNS = ((0xAA, 0xAA), (0xB5, 0xB5), (0xBA, 0xBA), (0x2B0, 0x36F), (0x20D0, 0x214F),
         (0x1AB0, 0x1AFF), (0x1DC0, 0x1DFF), (0xFE00, 0xFE0F), (0xFE20, 0xFE2F),
         (0x1D400, 0x1D7FF), (0xE0100, 0xE01EF))
NOT_SCRIPTS = {"superscript", "subscript", "modifier", "ligature", "mathematical"}


@functools.lru_cache(maxsize=1 << 15)
def script(c):
    """The writing system of a letter or mark, or None for digits, signs and emoji."""
    if "a" <= c <= "z" or "A" <= c <= "Z":
        return "latin"
    if c < "\x80" or unicodedata.category(c)[0] not in "LM" or any(a <= ord(c) <= b for a, b in SIGNS):
        return None
    name = unicodedata.name(c, "").split()
    while name and name[0] in ("HALFWIDTH", "FULLWIDTH", "COMBINING"):
        del name[0]
    if not name:
        return None
    word = name[0].lower()
    if word in NOT_SCRIPTS:
        return None
    return JOINED.get(word, word)


def scripts_of(text):
    return {s for s in map(script, text) if s}


def title(name):
    return "Other" if name == OTHER else NICE.get(name, name.capitalize())


def count(tokens):
    """{writing system: words with a letter of it}."""
    out = {}
    for t in tokens:
        for s in scripts_of(t):
            out[s] = out.get(s, 0) + 1
    return out


def small(name, counts):
    """Listed under "Other". Latin has its own entry in any case."""
    return name != "latin" and counts[name] < SMALL


def table(counts):
    """For the dashboard: [{"id", "name", "words"}], most words first, small ones as one."""
    big = sorted((s for s in counts if not small(s, counts)), key=lambda s: (-counts[s], s))
    out = [{"id": s, "name": title(s), "words": counts[s]} for s in big]
    rest = sum(n for s, n in counts.items() if small(s, counts))
    if rest:
        out.append({"id": OTHER, "name": title(OTHER), "words": rest})
    return out


def read_vocab(path):
    """(texts, types) from a GGUF file."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def get(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def text():
            return f.read(get("<Q"))

        def skip(kind):
            if kind == 8:
                f.seek(get("<Q"), 1)
            elif kind == 9:
                sub, n = get("<I"), get("<Q")
                if sub in sizes:
                    f.seek(n * sizes[sub], 1)
                else:
                    for _ in range(n):
                        skip(sub)
            else:
                f.seek(sizes[kind], 1)

        try:
            if f.read(4) != b"GGUF":
                raise ValueError("not a GGUF file")
            get("<I")
            get("<Q")
            tokens = types = None
            for _ in range(get("<Q")):
                key, kind = text(), get("<I")
                if key == b"tokenizer.ggml.tokens":
                    get("<I")
                    tokens = [text().decode("utf-8", "replace") for _ in range(get("<Q"))]
                elif key == b"tokenizer.ggml.token_type":
                    get("<I")
                    n = get("<Q")
                    types = struct.unpack("<%di" % n, f.read(4 * n))
                else:
                    skip(kind)
                if tokens is not None and types is not None:
                    return tokens, types
        except (struct.error, KeyError):
            raise ValueError("damaged GGUF file")
    raise ValueError("no word list in the GGUF file")


def pieces(words):
    """Every piece an extra word could be written with."""
    out = set()
    for word in words:
        for form in (word, word.lower(), word.upper(), word.capitalize()):
            s = "\u2581" + "\u2581".join(form.split())
            out.update(s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1))
    return out


def select(tokens, types, scripts, extra=()):
    counts = count(tokens)
    allowed = set(scripts)
    for name in allowed - {OTHER}:
        if name not in counts and name != "latin":
            raise ValueError("unknown writing system: %s" % name)
    if OTHER in allowed:
        allowed |= {s for s in counts if small(s, counts)}
    more = pieces(extra)
    # plain A-Z always stays: code and tool calls are written with it
    return [i for i, (t, kind) in enumerate(zip(tokens, types))
            if kind in SPECIAL_TYPES or t in more
            or all(c < "\x80" or script(c) is None or script(c) in allowed for c in t)]


def write(path, numbers):
    with open(path + ".tmp", "w") as f:
        f.write("".join("%d\n" % n for n in numbers))
    os.replace(path + ".tmp", path)


def build(gguf, path, scripts, extra=()):
    """Write the list; returns (words kept, words in all)."""
    tokens, types = read_vocab(gguf)
    numbers = select(tokens, types, scripts, extra)
    write(path, numbers)
    return len(numbers), len(tokens)


def main():
    p = argparse.ArgumentParser(description="Make a word list for sme.")
    p.add_argument("gguf")
    p.add_argument("out")
    p.add_argument("--scripts", default="latin",
                   help="writing systems, by comma: latin, arabic, cyrillic, ... or other")
    p.add_argument("--words", help="text file with extra words, one per line")
    a = p.parse_args()
    extra = []
    if a.words:
        with open(a.words, encoding="utf-8") as f:
            extra = [line.strip() for line in f if line.strip()]
    try:
        kept, total = build(a.gguf, a.out, [c for c in a.scripts.split(",") if c], extra)
    except (OSError, ValueError) as e:
        sys.exit("wordlist: %s" % e)
    print("%d of %d words kept" % (kept, total))


if __name__ == "__main__":
    main()
