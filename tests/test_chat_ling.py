"""The chat text and the reading of tool calls for Ling 3.0.

data/chat_ling.json holds what llama.cpp's /apply-template writes for the chats below.
To make it again, start llama-server with the Ling 3.0 Tiny GGUF (--jinja
--no-prefill-assistant) and run:
    python3 tests/test_chat_ling.py --save http://127.0.0.1:8095
The tests themselves need no server.
"""
import json
import os
import sys
import unittest
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "small_moe", "app"))

import chat          # noqa: E402
import chat_ling     # noqa: E402

REFS = os.path.join(HERE, "data", "chat_ling.json")
TEXT, COUNT = {"type": "string"}, {"type": "integer", "minimum": 0, "maximum": 100}


def tool(name, properties=None, required=(), description=None):
    f = {"name": name}
    if description is not None:
        f["description"] = description
    if properties is not None:
        f["parameters"] = {"type": "object", "properties": properties, "required": list(required)}
    return {"type": "function", "function": f}


TOOLS = [
    tool("set_lamp", {"room": TEXT, "level": COUNT, "warm": {"type": "boolean"},
                      "colors": {"type": "array", "items": TEXT}, "extra": {"type": "object"},
                      "when": {"anyOf": [TEXT, {"type": "integer"}]}, "mode": {"enum": ["1", "slow"]}},
         ["room"], "Zet een lamp \"aan\" — چراغ\n\tnow <x> & \U0001F4A1"),
    tool("read_room", {"room": TEXT, "digits": {"type": "number"}}),
    tool("ping"),
]


def call(name, arguments, ident="a1"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


def user(text):
    return {"role": "user", "content": text}


def model(text, **more):
    return dict({"role": "assistant", "content": text}, **more)


def answer(text, **more):
    return dict({"role": "tool", "content": text}, **more)


def system(text):
    return {"role": "system", "content": text}


def chats():
    """(messages, tools) of every case; each is tried with thinking on and off."""
    every = json.dumps({"room": "hall", "level": 40, "warm": False, "colors": ["red", "آبی"], "extra": {"a": [1, None]},
                        "ratio": 2.5, "one": 1.0, "big": 1e22, "text": "two\nlines\n", "none": None, "empty": ""},
                       ensure_ascii=False)
    two = [call("read_room", '{"room": "hall"}'), call("ping", "{}", "a2")]
    plain = [
        [user("Turn on the lamp.")],
        [system("You help at home."), user("Hoi")],
        [system(""), user("")],
        [{"role": "developer", "content": "Be short."}, user("  spaces  \n")],
        [system("Here: detailed thinking on."), user("q")],
        [system("detailed thinking off"), user("q")],
        [user("سلام"), model("باشه."), user("ممنون")],
        [user("a"), model("b")],
        [user("a"), model("done", reasoning_content="\n\nfirst\nsecond\n"), user("b")],
        [user("a"), model("\n\ndone", reasoning_content="\n"), user("b")],
        [user("a"), model("<think>\ninside\n</think>\n\nanswer"), user("b")],
        [system([{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]),
         user([{"type": "text", "text": "x"}, {"type": "text", "text": "y"}])],
        [user("a"), system("A later note."), user("b")],
    ]
    with_calls = [
        [user("lamp?"), model(None, tool_calls=[call("read_room", '{"room": "hall"}')]),
         answer("off", tool_call_id="a1"), model("It is off."), user("thanks")],
        [user("both"), model("Let me look.", tool_calls=two, reasoning_content="Two calls."),
         answer("on", name="read_room"), answer('{"ok": true}\n')],
        [user("all"), model("", tool_calls=[call("set_lamp", every)]), answer(None)],
        [user("none"), model("x", tool_calls=[call("ping", "{}"), call("ping", "{}", "a2")]),
         answer("1"), answer("2"), user("next")],
        [user("open"), model("", tool_calls=two)],
    ]
    return ([(m, []) for m in plain] + [(m, TOOLS) for m in plain[:6] + with_calls])


def save(url):
    out = []
    for messages, tool_list in chats():
        for thinking in (False, True):
            body = {"messages": messages, "chat_template_kwargs": {"enable_thinking": thinking}}
            if tool_list:
                body["tools"] = tool_list
            req = urllib.request.Request(url + "/apply-template", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                out.append(json.load(r)["prompt"])
    with open(REFS, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))


class RenderTest(unittest.TestCase):
    def test_same_as_llama_cpp(self):
        with open(REFS, encoding="utf-8") as f:
            refs = iter(json.load(f))
        count = 0
        for messages, tool_list in chats():
            for thinking in (False, True):
                self.assertEqual(chat_ling.render(messages, tool_list, thinking), next(refs))
                count += 1
        self.assertIsNone(next(refs, None))
        self.assertEqual(count, 2 * len(chats()))

    def test_beginning_is_the_part_that_stays(self):
        for messages, tool_list in chats():
            head = chat_ling.beginning(messages, tool_list, True)
            self.assertEqual(head, chat_ling.beginning(messages, tool_list, False))
            for thinking in (False, True):      # only the line about thinking comes after it
                text = chat_ling.render(messages, tool_list, thinking)
                self.assertTrue(text.startswith(head))
                self.assertRegex(text[len(head):], r"^(detailed thinking (on|off))?<\|role_end\|>")
            self.assertNotIn("<role>HUMAN</role>", head)

    def test_refused(self):
        for bad in ([], [{"role": "other", "content": "x"}], [user("a\0b")],
                    [model("", tool_calls=[call("ping", "{broken")])]):
            with self.assertRaises(chat.BadChat):
                chat_ling.render(bad)


def made(name, *pairs):
    """A call as the model writes it."""
    inside = "\n".join("<arg_key>%s</arg_key>\n<arg_value>%s</arg_value>" % p for p in pairs)
    return "<tool_call>%s\n%s\n</tool_call>" % (name, inside)


class CallsTest(unittest.TestCase):
    def read(self, text, names=None):
        return chat_ling.tools.parse_calls(text, names, False, TOOLS)

    def test_schema_decides_what_a_value_is(self):
        pairs = [("room", "12"), ("level", "40"), ("warm", "true"), ("colors", '["a"]'), ("extra", '{"a": null}'),
                 ("mode", "1")]
        self.assertEqual(self.read(made("set_lamp", *pairs))[1], [("set_lamp", {
            "room": "12", "level": 40, "warm": True, "colors": ["a"], "extra": {"a": None}, "mode": "1"})])
        for written, value in (("5", 5), ("five", "five"), ("true", "true")):
            self.assertEqual(self.read(made("set_lamp", ("when", written)))[1][0][1], {"when": value})

    def test_what_is_no_json_stays_text(self):
        for written in ("many", "NaN", "{1}", ""):
            self.assertEqual(self.read(made("set_lamp", ("level", written)))[1][0][1], {"level": written})
        self.assertEqual(self.read(made("other", ("a", "[1]"), ("b", "x y")))[1], [("other", {"a": [1], "b": "x y"})])

    def test_strings_are_not_touched(self):
        for value in (" padded ", "two\nlines", '"quoted"', "a < b </x> \\n", "", '{"x": 1}'):
            self.assertEqual(self.read(made("set_lamp", ("room", value)))[1][0][1], {"room": value})

    def test_several_calls_and_text_around(self):
        text = "Sure.\n" + made("read_room", ("room", "hall")) + "\n<tool_call>ping\n</tool_call>\n"
        self.assertEqual(self.read(text), ("Sure.\n", [("read_room", {"room": "hall"}), ("ping", {})]))
        self.assertEqual(self.read("<tool_call>ping\n\n</tool_call>"), ("", [("ping", {})]))

    def test_broken_calls_stay_text(self):
        good = made("ping")
        for text in ("<tool_call>", "<tool_call>ping", "<tool_call>ping x</tool_call>",
                     "<tool_call>read_room\n<arg_key>room</arg_key>\n<arg_value>hall\n</tool_call>",
                     "<tool_call>read_room\n<arg_key>room</arg_key>\n</tool_call>", "just text"):
            self.assertEqual(self.read(text), (text, []))
            self.assertEqual(self.read(good + text), (text, [("ping", {})]))
        self.assertEqual(self.read(good, names=["read_room"]), (good, []))

    def test_what_was_read_is_written_back_the_same(self):
        written = made("set_lamp", ("room", "hall"), ("level", "40")).replace("</arg_value>\n<arg_key>",
                                                                           "</arg_value><arg_key>")
        (name, args), = self.read(written)[1]
        prompt = chat_ling.render([user("a"), model("", tool_calls=[call(name, args)])], TOOLS)
        self.assertIn("<think></think>" + written + "<|role_end|>", prompt)


class FormTest(unittest.TestCase):
    """The templates of forced calls: every way through them is a call that is read back."""

    def ways(self, parts, at=0, text=""):
        if at == len(parts):
            yield text
            return
        part = parts[at]
        if "jump" in part:
            for to in part["jump"]:
                yield from self.ways(parts, to, text)
            return
        fill = part.get("text")
        fills = [fill] if fill is not None else part.get("one_of") or (["7"] if "int" in part else ["w"])
        for to in part.get("next", [at + 1]):
            self.assertGreater(to, at)
            yield from self.ways(parts, to, text + fills[-1])

    def test_every_way_is_one_call(self):
        optional = tool("all_optional", {"a": TEXT, "b": COUNT, "c": {"enum": ["x", "y"]}})
        mixed = tool("mixed", {"a": TEXT, "b": {"type": "number", "minimum": 0, "maximum": 9}, "c": TEXT}, ["b"])
        for t in (optional, mixed, tool("ping"), tool("one", {"a": TEXT}), tool("must", {"a": TEXT}, ["a"])):
            template, = chat_ling.tools.choices_calls([t])
            needed = set(t["function"].get("parameters", {}).get("required", []))
            seen = set()
            for text in self.ways(template):
                plain, calls = chat_ling.parse_calls(text, None, True, [t])
                self.assertEqual((plain, len(calls)), ("", 1), text)
                self.assertTrue(needed <= set(calls[0][1]), text)
                seen.add(tuple(calls[0][1]))
            fields = len(t["function"].get("parameters", {}).get("properties", {}))
            self.assertEqual(len(seen), 2 ** (fields - len(needed)), t["function"]["name"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--save"]:
        save(sys.argv[2])
    else:
        unittest.main()
