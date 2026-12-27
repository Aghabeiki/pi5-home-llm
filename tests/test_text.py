"""Chat text, tool calls and forced forms: what the app writes for the engine and reads back.

data/thinkchats.json holds what llama.cpp's chat formatting writes for Gemma 4
with thinking on and off. The last tests need a C compiler and no model: they
pack a word list of a few hundred words and follow forms with the engine's code.
"""
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "small_moe", "engine")
sys.path.insert(0, os.path.join(HERE, "..", "small_moe", "app"))

import answers       # noqa: E402
import chat          # noqa: E402
import chat_ling     # noqa: E402
import server        # noqa: E402
import tools         # noqa: E402
import wordlists     # noqa: E402

Q = tools.Q
TEXT = {"type": "string"}


def tool(name, properties, required=(), **more):
    parameters = dict({"type": "object", "properties": properties, "required": list(required)}, **more)
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


class ChatTest(unittest.TestCase):
    def test_same_as_llama_cpp_with_thoughts(self):
        with open(os.path.join(HERE, "data", "thinkchats.json"), encoding="utf-8") as f:
            chats = json.load(f)
        for i, c in enumerate(chats):
            self.assertEqual(chat.render(c["messages"], c["tools"], c["thinking"]), c["prompt"], i)

    def test_free_objects_and_null_lists(self):
        free = {"type": "object", "additionalProperties": True, "title": "Data"}
        t = tool("f", {"d": free, "e": {"type": "object", "additionalProperties": False}})
        t["function"]["parameters"]["required"] = None
        text = chat.render([{"role": "user", "content": "q"}], tools.check([t]))
        self.assertIn("additionalProperties:{type:%s%s}" % (Q, Q), text)
        tools.check([{"type": "function", "function": {"name": "g", "parameters": {
            "type": "object", "properties": None, "required": None}}}])

    def test_zero_byte_anywhere(self):
        call = {"id": "1", "function": {"name": "f", "arguments": '{"a":"x\\u0000y"}'}}
        q = {"role": "user", "content": "q"}
        answered = [q, {"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "1", "content": "r"}]
        for render in (chat.render, chat_ling.render):
            for messages in ([q, {"role": "user", "content": "a\0"}], answered):
                with self.assertRaises(chat.BadChat):
                    render(messages)
        with self.assertRaises(chat.BadChat):
            chat.render([q], [tool("a", {"b\0": TEXT})])

    def test_very_deep_values(self):
        deep = '{"a":' + "[" * 2000 + "]" * 2000 + "}"
        said = {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": deep}}]}
        with self.assertRaises(chat.BadChat):
            chat.render([{"role": "user", "content": "q"}, said])
        schema = TEXT
        for _ in range(3000):
            schema = {"anyOf": [schema]}
        for build in (tools.choices_calls, chat_ling.choices_calls):
            with self.assertRaises(tools.TooComplex):
                build([tool("t", {"a": schema})])


def walk(parts, rng, texts, at=0):
    """One text that the form allows; a free text is taken from texts."""
    out = ""
    while at < len(parts):
        part = parts[at]
        after = part.get("next", [at + 1])
        assert all(at < n <= len(parts) for n in after + part.get("jump", []))
        if "jump" in part:
            at = rng.choice(part["jump"])
            continue
        if "text" in part:
            out += part["text"]
        elif "one_of" in part:
            out += rng.choice(part["one_of"])
        elif "int" in part:
            out += str(rng.randint(*part["int"]))
        else:
            text = rng.choice(texts)
            out += json.dumps(text, ensure_ascii=False)[1:-1] if "string" in part else text
        at = rng.choice(after)
    return out


def leaf(rng):
    return rng.choice([
        TEXT, {"type": "string", "enum": ["a", "b c", "12", "true", "C:\\temp", 'say "x"']},
        {"enum": [1, 2.5, "z", True, None]}, {"const": "k"}, {"const": None}, {"type": "null"},
        {"type": ["string", "null"]}, {"type": "integer", "minimum": -3, "maximum": 9}, {"type": "boolean"},
        {"type": "number", "minimum": -3, "maximum": 5}, {"type": "array", "items": TEXT},
        {"type": "array", "items": {"type": "string", "enum": ["p", "q"]}},
        {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 3}},
        {"anyOf": [{"type": "boolean"}]}, {"oneOf": [{"type": "integer"}, {"type": "boolean"}]}])


def fits(v, s):
    for word in ("anyOf", "oneOf"):
        if word in s:
            return any(fits(v, x) for x in s[word])
    if "const" in s:
        return v == s["const"]
    if "enum" in s:
        return any(v == x and type(v) is type(x) for x in s["enum"])
    t = s["type"]
    if isinstance(t, list):
        return any(fits(v, dict(s, type=x)) for x in t)
    if t == "null":
        return v is None
    if t in ("string", "boolean"):
        return isinstance(v, str if t == "string" else bool)
    if t == "array":
        return isinstance(v, list) and all(fits(x, s["items"]) for x in v)
    kinds = (int,) if t == "integer" else (int, float)
    return type(v) in kinds and s.get("minimum", -1e13) <= v <= s.get("maximum", 1e13)


class FormTest(unittest.TestCase):
    FREE = ["", "w", "two words", 'She said "hi"', "C:\\new\\table", "a\nb", "سلام", "{a}", "[1]", "x, y"]

    def test_every_form_is_read_back_with_the_values_it_allows(self):
        rng = random.Random(3)
        for n in range(1500):
            keys = rng.sample(["a", "B", "c", "d_e"], rng.randint(0, 3))
            properties = {k: leaf(rng) for k in keys}
            required = [k for k in keys if rng.random() < .5]
            t = tool("f", properties, required)
            for module in (tools, chat_ling.tools):
                choices = chat_ling.choices_calls if module is chat_ling.tools else tools.choices_calls
                text = walk(choices([t])[0], rng, self.FREE)
                plain, calls = module.parse_calls(text, [t])
                self.assertEqual((plain, len(calls)), ("", 1), text)
                self.check(calls[0][1], properties, required, text)
            schema = t["function"]["parameters"]
            text = walk(tools.choices_json(schema)[0], rng, self.FREE)
            self.check(json.loads(text), properties, required, text)

    def check(self, values, properties, required, text):
        self.assertTrue(set(required) <= set(values), text)
        for key, v in values.items():
            # Ling writes null and the word "null" the same way
            self.assertTrue(fits(v, properties[key]) or v is None, (properties[key], text))

    def test_free_text_has_no_limit_of_its_own(self):
        for choices, kind in ((tools.choices_calls, "raw"), (chat_ling.choices_calls, "raw")):
            part, = [p for p in choices([tool("t", {"a": TEXT}, ["a"])])[0] if kind in p]
            self.assertEqual(part[kind], -1)
        schema = {"type": "object", "properties": {"a": {"type": "string", "maxLength": 7}}}
        self.assertIn({"string": 7}, tools.choices_json(schema)[0])

    def test_large_numbers(self):
        part, = [p for p in tools.choices_calls([tool("t", {"a": {"type": "integer"}}, ["a"])])[0] if "int" in p]
        self.assertEqual(part["int"], [-10 ** 12, 10 ** 12])

    def test_decimals_stay_inside_the_limits(self):
        def ways(parts, at=0, text=""):
            if at == len(parts):
                yield text
                return
            part = parts[at]
            if "jump" in part:
                for to in part["jump"]:
                    yield from ways(parts, to, text)
                return
            if "int" in part:
                fills = [str(i) for i in range(part["int"][0], part["int"][1] + 1)]
            else:
                fills = part.get("one_of") or [part["text"]]
            for fill in fills:
                for to in part.get("next", [at + 1]):
                    yield from ways(parts, to, text + fill)

        written = tools.Written('"', str, "string")
        for low, high in ((0, 5), (-3, 0), (-3, 3), (0.5, 5.5), (-1.5, -0.2), (5, 30), (0.2, 0.8), (7, 7)):
            got = set(ways(tools._value_parts({"type": "number", "minimum": low, "maximum": high}, written, "x")))
            self.assertTrue(all(low <= float(x) <= high for x in got), (low, high, sorted(got)))
            for tenth in range(round(low * 10), round(high * 10) + 1):
                if tenth % 10:
                    self.assertIn("%.1f" % (tenth / 10), got, (low, high))
                else:
                    self.assertIn(str(tenth // 10), got, (low, high))

    def test_ling_lists_are_json(self):
        items = {"type": "array", "items": {"type": "string", "enum": ["light"]}}
        t = tool("on", {"domain": items, "names": {"type": "array", "items": TEXT}}, ["domain", "names"])
        text = walk(chat_ling.choices_calls([t])[0], random.Random(1), ['a "b"'])
        self.assertEqual(chat_ling.tools.parse_calls(text, [t])[1],
                         [("on", {"domain": ["light"], "names": ['a "b"']})])


class ReadTest(unittest.TestCase):
    def test_spaces_and_odd_numbers(self):
        for body, want in (
                ("{ }", {}), ("{a:%sx%s }" % (Q, Q), {"a": "x"}), ("{a:%sx%s , b:1 }" % (Q, Q), {"a": "x", "b": 1}),
                ('{\n  "b": 1,\n  "l": [ "a" ] \n}', {"b": 1, "l": ["a"]}), ("{ l:[ ], o:{ } }", {"l": [], "o": {}}),
                ("{ %sk%s : 2}" % (Q, Q), {"k": 2}), ("{minutes:05}", {"minutes": "05"}),
                ("{pin:0042, n:3}", {"pin": "0042", "n": 3})):
            text = "<|tool_call>call:f%s <tool_call|>" % body
            self.assertEqual(tools.parse_calls(text), ("", [("f", want)]), body)

    def test_a_call_behind_an_unreadable_one(self):
        for module, bad, good in (
                (tools, "<|tool_call>call:f{a:", "<|tool_call>call:g{}<tool_call|>"),
                (chat_ling.tools, "<tool_call>f\n<arg_key>a</arg_key>\n</tool_call>", "<tool_call>g\n</tool_call>")):
            self.assertEqual(module.parse_calls(bad + " and " + good), (bad + " and ", [("g", {})]))
            self.assertEqual(module.parse_calls(good + bad + good), (bad, [("g", {}), ("g", {})]))

    def test_ling_type_behind_ref(self):
        t = tool("f", {"a": {"$ref": "#/$defs/name"}, "b": {"anyOf": [{"$ref": "#/definitions/n"}]}},
                 **{"$defs": {"name": TEXT}, "definitions": {"n": {"type": "integer"}}})
        text = "<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>12</arg_value>\n" \
               "<arg_key>b</arg_key>\n<arg_value>5</arg_value>\n</tool_call>"
        self.assertEqual(chat_ling.tools.parse_calls(text, [t])[1], [("f", {"a": "12", "b": 5})])


class ThoughtsTest(unittest.TestCase):
    def read(self, talk, text, inside=False, size=1000):
        split = server.Thoughts(inside, talk=talk)
        pieces = [text[i:i + size] for i in range(0, len(text), size)]
        got = [split.feed(p) for p in pieces] + [split.feed("", True)]
        return "".join(t for t, _ in got), "".join(a for _, a in got)

    def test_ling_talks_about_its_marks(self):
        answer = "The <think> tag opens a thought and </think> closes it. More text."
        for size in (1, 3, 1000):
            self.assertEqual(self.read(chat_ling, answer, size=size), ("", answer))
            self.assertEqual(self.read(chat_ling, "hm\n</think>\n" + answer, True, size), ("hm", answer))
            # before the answer the marks still count
            self.assertEqual(self.read(chat_ling, "<think>hm</think>ok", size=size), ("hm", "ok"))

    def test_gemma_may_think_after_text(self):
        self.assertEqual(self.read(chat, "a<|channel>thought\nhm<channel|>b"), ("hm", "ab"))


class ConfirmationTest(unittest.TestCase):
    def test_errors_in_other_shapes(self):
        for bad in ('{"isError": true}', '{"result": "Error: device not found"}',
                    '{"content": [{"type": "text", "text": "Error: no such lamp"}]}', '["failed"]'):
            self.assertFalse(answers.succeeded(bad), bad)
        self.assertTrue(answers.succeeded('{"isError": false, "content": [{"type": "text", "text": "on"}]}'))


class WordlistBuildTest(unittest.TestCase):
    def test_a_failed_build_is_not_building_for_ever(self):
        with tempfile.TemporaryDirectory() as folder:
            lists = wordlists.Wordlists(folder, lambda: __file__)
            with open(lists.extra_file, "w") as f:
                f.write("old\n")
            with self.assertRaises(UnicodeError):
                lists.build(["latin"], "half a letter \udcff")
            self.assertFalse(lists.building)
            self.assertEqual(lists.extra(), "old\n")


# ---- the form in the engine, with a word list made for it ----

HARNESS = r"""
#define main engine_main
#include "engine.c"
#undef main
/* harness LIST.bin, stdin: {"choices": [...], "words": [...]}. For every word of
 * "words": the words the form allows before it, then whether it was taken. */
int main(int argc, char **argv)
{
    static char block[1 << 20], line[1 << 20];
    FILE *f = fopen(argv[argc - 1], "rb");
    if (!f || !fread(block, 1, sizeof block, f) || !fgets(line, sizeof line, stdin))
        return 2;
    Tok *tok = tok_open(block);
    const char *p = line;
    J *q = json_value(&p, 0);
    Form form;
    const char *bad = form_read(&form, get(q, "choices"));
    if (bad) {
        puts(bad);
        return 3;
    }
    Lexicon *lex = lex_build(tok);
    static uint8_t allow[4096];
    static int list[4096];
    for (const J *w = get(q, "words")->child; w; w = w->next) {
        int word = (int)w->num, n = form_allowed(&form, lex, allow, tok_count(tok), list);
        for (int i = 0; i < n; i++)
            printf("%d ", list[i]);
        char piece[TOK_PIECE_MAX];
        int len = tok_decode(tok, word, piece);
        int ok = form_word(&form, piece, len, lex->mark[word]);
        printf("| %d %d %d\n", allow[word], ok, form_complete(&form));
    }
    return 0;
}
"""
WORDS = ["a", "ab", "abcdef", " ", '"', "\\", "\n", '"}', "say \"a\"", "é", "}", "\x01", "</v>", "<m>", ">", "\""]
MARKS = ("</v>", "<m>")     # user defined words


def letters_of(data):
    """A byte-level word list writes every byte as one letter."""
    plain = [b for b in range(256) if 0x21 <= b <= 0x7e or 0xa1 <= b <= 0xac or 0xae <= b]
    others = [b for b in range(256) if b not in plain]
    return "".join(chr(b) if b in plain else chr(256 + others.index(b)) for b in data)


def small_gguf(path):
    """256 byte words, then WORDS. Returns {text: number}."""
    words = [bytes([b]) for b in range(256)]
    words += [w.encode() for w in WORDS if w.encode() not in words]
    listed = [w.decode() if w.decode("latin-1") in MARKS else letters_of(w) for w in words]
    types = [4 if w.decode("latin-1") in MARKS else 1 for w in words]

    def text(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data

    def strings(key, values):
        return text(key) + struct.pack("<IIQ", 9, 8, len(values)) + b"".join(text(v) for v in values)

    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 5))
        f.write(text("tokenizer.ggml.model") + struct.pack("<I", 8) + text("gpt2"))
        f.write(text("tokenizer.ggml.pre") + struct.pack("<I", 8) + text("bailingmoe2"))
        f.write(strings("tokenizer.ggml.tokens", listed) + strings("tokenizer.ggml.merges", ["a b"]))
        f.write(text("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types)))
        f.write(struct.pack("<%di" % len(types), *types))
    return {w.decode("latin-1") if len(w) == 1 else w.decode(): i for i, w in enumerate(words)}


@unittest.skipUnless(shutil.which("gcc"), "needs gcc")
class EngineFormTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        source = os.path.join(cls.dir, "harness.c")
        with open(source, "w") as f:
            f.write(HARNESS)
        cls.harness = os.path.join(cls.dir, "harness")
        # only the form and what it uses is linked: no model, no kernels
        subprocess.run(["gcc", "-std=c11", "-O1", "-D_GNU_SOURCE=", "-ffunction-sections", "-fdata-sections",
                        "-Wl,--gc-sections", "-I", ENGINE, source, os.path.join(ENGINE, "tokenizer.c"),
                        "-o", cls.harness, "-lm", "-pthread"], check=True)
        gguf, cls.block = os.path.join(cls.dir, "w.gguf"), os.path.join(cls.dir, "w.tok")
        cls.number = small_gguf(gguf)
        pack = os.path.join(cls.dir, "pack.c")
        with open(pack, "w") as f:
            f.write('#include "tokenizer.h"\nint main(int c, char **v)\n'
                    '{ FILE *f = fopen(v[c - 1], "wb"); return !f || tok_pack(v[1], f) || fclose(f); }\n')
        subprocess.run(["gcc", "-std=c11", "-D_GNU_SOURCE=", "-I", ENGINE, pack,
                        os.path.join(ENGINE, "tokenizer.c"), "-o", pack[:-2]], check=True)
        subprocess.run([pack[:-2], gguf, cls.block], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def follow(self, parts, words):
        """Per word: (the allowed words before it, was it taken, is the form complete)."""
        ask = json.dumps({"choices": [parts], "words": [self.number[w] for w in words]})
        out = subprocess.run([self.harness, self.block], input=ask + "\n", capture_output=True, text=True,
                             check=True, timeout=30).stdout.splitlines()
        result = []
        for word, line in zip(words, out):
            allowed, rest = line.split("|")
            allow, ok, complete = map(int, rest.split())
            self.assertEqual(allow, ok, "allowed and taken differ for %r" % word)
            result.append(({w for w, n in self.number.items() if str(n) in allowed.split()}, ok, complete))
        return result

    def test_raw_text_takes_quotes_and_line_ends_but_no_mark(self):
        parts = [{"text": "<m>"}, {"raw": -1}, {"text": "</v>>"}]
        steps = self.follow(parts, ["<m>", '"', "\\", "\n", "é", "say \"a\"", "</v>", ">"])
        self.assertTrue(all(ok for _, ok, _ in steps))
        inside = steps[1][0]
        self.assertTrue({"a", '"', "\\", "\n", "say \"a\"", "}", ">", "</v>"} <= inside)
        self.assertFalse({"<m>", "\x01"} & inside)      # a mark only as the fixed text
        self.assertEqual(steps[-1][2], 1)
        self.assertEqual(steps[-1][0], {">"})           # the mark closed the text: nothing else follows

    def test_json_text_is_as_before(self):
        steps = self.follow([{"text": '"'}, {"string": -1}, {"text": '"}'}], ['"', "a", '"}'])
        self.assertFalse({"\n", "say \"a\""} & steps[1][0])
        self.assertTrue({"a", '"', '"}', "\\", "</v>"} <= steps[1][0])
        self.assertEqual(steps[-1][2], 1)

    def test_a_limit_counts_letters(self):
        steps = self.follow([{"text": '"'}, {"string": 3}, {"text": '"}'}], ['"', "é", "ab", '"}'])
        self.assertIn("ab", steps[1][0])
        self.assertNotIn("abcdef", steps[1][0])
        self.assertIn("ab", steps[2][0])                # two letters left
        self.assertNotIn("a", steps[3][0])              # none left
        self.assertEqual(steps[3][0] & {'"}', '"', "}"}, {'"}', '"'})

    def test_the_engine_follows_what_the_app_writes(self):
        rng = random.Random(8)
        free = ["", "two words", 'She said "hi"', "C:\\new", "a\nb", "سلام", "</x>"]
        for _ in range(60):
            keys = rng.sample(["a", "B", "c"], rng.randint(0, 3))
            t = tool("f", {k: leaf(rng) for k in keys}, [k for k in keys if rng.random() < .5])
            for parts in (tools.choices_calls([t])[0], chat_ling.choices_calls([t])[0],
                          tools.choices_json(t["function"]["parameters"])[0]):
                text = walk(parts, rng, free).encode()
                ask = json.dumps({"choices": [parts], "words": list(text)})     # byte b is word b
                out = subprocess.run([self.harness, self.block], input=ask + "\n", capture_output=True,
                                     text=True, check=True, timeout=30).stdout.splitlines()
                self.assertEqual([line.split("|")[1].split()[:2] for line in out], [["1", "1"]] * len(text),
                                 (text, parts))
                self.assertEqual(out[-1].split()[-1], "1", text)

    def test_long_text_has_no_limit(self):
        parts = [{"text": "<m>"}, {"raw": -1}, {"text": "</v>"}]
        steps = self.follow(parts, ["<m>"] + ["abcdef"] * 200 + ["</v>"])
        self.assertTrue(all(ok for _, ok, _ in steps))
        self.assertEqual(steps[-1][2], 1)


if __name__ == "__main__":
    unittest.main()
