#!/usr/bin/env python3
"""Checks of the engine against llama.cpp's saved answers (data/gemma).

  python3 tests/check_gemma.py --sme ./sme [--model gemma.sme] [--only refs,save]
  python3 tests/check_gemma.py --sme ./sme --arm ./sme-arm     # plus qemu
  python3 tests/check_gemma.py --sme ./sme --model gemma-4-e4b.sme --data tests/data/gemma/e4b

The saved answers come from data/gemma/make_refs.py with
llama-server --no-repack --cache-ram 0 -c 4096 -np 1 --port 8094.
"""
import argparse
import array
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "gemma")
NAMES = "en1 en2 en3 nl1 nl2 fa1 fa2 fa3".split()
FAILED = []


def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok:
        FAILED.append(what)


def ref(name):
    with open(os.path.join(ARGS.data, name + ".json"), encoding="utf-8") as f:
        r = json.load(f)
    while r["tokens"] and r["tokens"][-1] in (1, 50, 106):     # the engine does not send the end word
        r["tokens"].pop()
    return r


class Sme:
    def __init__(self, command, *options, model=None):
        limit = []
        if shutil.which("systemd-run"):
            limit = ["systemd-run", "--quiet", "--scope", "-p", "MemoryMax=" + os.environ.get("SME_MEM", "6G"),
                     "-p", "MemorySwapMax=0"]
        self.p = subprocess.Popen(limit + command + ["run", model or ARGS.model] + (list(options) or ["-c", "4096"]),
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.number = 0

    def ask(self, lines=None, **fields):
        self.number += 1
        self.p.stdin.write(json.dumps(dict(fields, id=self.number)) + "\n")
        self.p.stdin.flush()
        tokens, text = [], ""
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("the engine ended")
            d = json.loads(line)
            assert d["id"] == self.number, d
            if "debug" in d:
                if lines is not None:
                    lines.append(line.rstrip("\n"))
            elif "read" in d:           # how far a long read is
                continue
            elif "token" in d:
                if d["token"] >= 0:
                    tokens.append(d["token"])
                text += d["text"]
            else:
                return dict(d, tokens=tokens, text=text)

    def rss(self):
        with open("/proc/%d/status" % self.p.pid) as f:
            return {k: int(v.split()[0]) // 1024 for k, v in (l.split(":") for l in f)
                    if k in ("VmRSS", "VmHWM", "RssAnon")}

    def close(self):
        self.p.stdin.close()
        self.p.wait(30)


def same_words(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def test_refs():
    s = Sme([ARGS.sme])
    good = 0
    for name in NAMES + ["long1"]:
        r = ref(name)
        a = s.ask(tokens=r["prompt"], max=60, draft=0, want=[t for t, _ in r["first_top"]])
        b = r["tokens"][:60]
        k = same_words(a["tokens"], b)
        close = k == len(b) or (k < len(a["tokens"]) and a["tokens"][k] in r["top2"][k])
        diff = max(abs(x - y) for x, (_, y) in zip(a["first_logprobs"], r["first_top"]))
        note = "" if k == len(b) else ", first difference %s llama's top 2 (its margin %.3f)" % (
            "in" if close else "NOT in", r["margin"][k])
        print("      %s: %d of %d words equal%s; first word: largest difference %.3f" %
              (name, k, len(b), note, diff))
        check(diff <= 0.3, "%s: first word within 0.3 for llama.cpp's top 10" % name)
        if name != "long1":
            good += bool(close)
        else:
            check(close, "long1 (%d words, past the ring): greedy words" % len(r["prompt"]))
    check(good >= 6, "greedy words: %d of 8 prompts equal for 60 words or parted at a close choice" % good)
    s.close()


def test_helper():
    s = Sme([ARGS.sme])
    for temp in (0, 1.0):
        for name in NAMES:
            p = ref(name)["prompt"]
            a = s.ask(tokens=p, max=80, temp=temp, seed=7, draft=0)
            s.ask(tokens=ref("en1")["prompt"], max=1)     # forget the chat
            b = s.ask(tokens=p, max=80, temp=temp, seed=7, draft=4)
            check(a["tokens"] == b["tokens"] and a["text"] == b["text"],
                  "%s temp %g: helper on/off same words (%d; %d of %d guesses right, %.1f -> %.1f words/s)" %
                  (name, temp, len(a["tokens"]), b["draft_ok"], b["draft_n"],
                   a["n"] / a["write_s"], b["n"] / b["write_s"]))
    s.close()


def chat(*turns):
    out = "<bos>"
    for i, t in enumerate(turns):
        out += "<|turn>%s\n%s" % ("model" if i % 2 else "user", t)
        if i + 1 < len(turns) or i % 2 == 0:
            out += "<turn|>\n"
    return out + "<|turn>model\n"


def test_reuse():
    s = Sme([ARGS.sme])
    q = ref("en1")
    a = s.ask(text=chat(q["text"]), max=40)
    check(a.get("prompt_n") == len(q["prompt"]) and a["tokens"] == s.ask(tokens=q["prompt"], max=40)["tokens"],
          "text and word numbers give the same answer")
    a = s.ask(text=chat(q["text"]), max=40)
    second = chat(q["text"], a["text"], "Say it in Dutch.")
    b = s.ask(text=second, max=40)
    f = Sme([ARGS.sme])
    c = f.ask(text=second, max=40)
    check(b["cached_n"] > len(q["prompt"]) and b["tokens"] == c["tokens"],
          "second turn reuses %d of %d words and gives the same words as a fresh start" %
          (b["cached_n"], b["prompt_n"]))
    f.close()

    x = s.ask(text=chat("Count from one to thirty in words."), max=60, stop=["Seven", "seven"])
    check("even" not in x["text"] and x["n"] < 40 and x["n"] > 3, "stop text ends the answer: %r" % x["text"][-30:])
    s.close()


def test_ring():
    s = Sme([ARGS.sme])
    long = ref("long1")["prompt"]
    s.ask(tokens=long, max=30)
    near = long[:len(long) - 900] + ref("en1")["prompt"][1:]
    far = long[:100] + ref("en1")["prompt"][1:]
    a = s.ask(tokens=near, max=30)
    s.ask(tokens=long, max=2)
    b = s.ask(tokens=far, max=30)
    f = Sme([ARGS.sme])
    c = f.ask(tokens=near, max=30)
    f.ask(tokens=ref("en2")["prompt"], max=1)
    d = f.ask(tokens=far, max=30)
    check(a["cached_n"] == len(long) - 900 and a["tokens"] == c["tokens"],
          "going back 900 words reuses the memory, same words")
    check(b["cached_n"] == 0 and b["tokens"] == d["tokens"],
          "going back further than the ring reads again, same words")
    s.close()
    f.close()


def notes(subject, count):
    """A chat of 10 to 12 words a note."""
    return "".join("Note %d: the %s number %d is kept on shelf %d.\n" % (i, subject, i, i % 7)
                   for i in range(count))


def test_two():
    a = chat(notes("blue box", 40) + "Which shelf is box number 9 on?")
    b = chat("Say hello in Dutch.")
    s = Sme([ARGS.sme])
    first = s.ask(text=a, max=20)
    again = chat(notes("blue box", 40) + "Which shelf is box number 9 on?", first["text"], "And box 11?")
    other = s.ask(text=b, max=20)
    x = s.ask(text=again, max=30)
    f = Sme([ARGS.sme])
    f.ask(text=a, max=20)
    y = f.ask(text=again, max=30)
    f.close()
    check(x["cached_n"] >= first["prompt_n"] - 8 and x["cached_n"] == y["cached_n"] and x["tokens"] == y["tokens"],
          "after a short request the long chat is still held (%d of %d words), same words as without it" %
          (x["cached_n"], x["prompt_n"]))

    # "held" says what a request would find and changes nothing
    h = [s.ask(cmd="held", text=t) for t in (again, b, chat("Something else."), again, b)]
    check(h[0] == dict(h[3], id=h[0]["id"]) and h[1] == dict(h[4], id=h[1]["id"]) and h[0]["ok"]
          and h[0]["n"] == x["prompt_n"] and h[0]["same"] == h[0]["n"] - 1 and h[1]["same"] == other["prompt_n"] - 1
          and h[2]["same"] < 10, "held: %s" % [(d["n"], d["same"], d["common"]) for d in h[:3]])
    z = s.ask(text=again, max=30)
    check(z["cached_n"] == h[0]["same"] and z["tokens"] == x["tokens"], "after held the request reuses what it said")

    # two long chats take turns
    c = chat(notes("green lamp", 40) + "Where is lamp number 5?")
    third = s.ask(text=c, max=20)
    c2 = chat(notes("green lamp", 40) + "Where is lamp number 5?", third["text"], "And lamp 6?")
    a2 = chat(notes("blue box", 40) + "Which shelf is box number 9 on?", first["text"], "And box 12?")
    x, z = s.ask(text=a2, max=30), s.ask(text=c2, max=30)
    f = Sme([ARGS.sme])
    y = f.ask(text=a2, max=30)
    f.close()
    f = Sme([ARGS.sme])
    w = f.ask(text=c2, max=30)
    f.close()
    check(x["cached_n"] > x["prompt_n"] - 30 and z["cached_n"] >= third["prompt_n"] - 8
          and x["tokens"] == y["tokens"] and z["tokens"] == w["tokens"],
          "two long chats: %d of %d and %d of %d words reused, same words" %
          (x["cached_n"], x["prompt_n"], z["cached_n"], z["prompt_n"]))
    s.close()


def test_two_stop():
    """A long read is stopped, a short request comes, then the long one again."""
    text = chat(notes("blue box", 60) + "Which shelf is box number 9 on?")
    s = Sme([ARGS.sme])
    s.p.stdin.write(json.dumps({"id": 500, "text": text, "max": 20}) + "\n")
    s.p.stdin.flush()
    time.sleep(5)
    s.p.stdin.write(json.dumps({"id": 500, "cmd": "stop"}) + "\n")
    s.p.stdin.flush()
    while not json.loads(s.p.stdout.readline()).get("done"):
        pass
    read = s.ask(cmd="held", text=text)["same"]
    s.ask(text=chat("Say hello in Dutch."), max=5)
    a = s.ask(text=text, max=20)
    s.close()
    f = Sme([ARGS.sme])
    b = f.ask(text=text, max=20)
    f.close()
    check(read > 0 and a["cached_n"] == read and a["tokens"] == b["tokens"],
          "a stopped read goes on after another request: %d of %d words kept, same words" % (read, a["prompt_n"]))


def test_two_save():
    a, b, c = [chat(notes(t, n) + "Count them.") for t, n in (("red cup", 30), ("old key", 6), ("tin can", 15))]
    with tempfile.TemporaryDirectory() as tmp:
        fa, fb, fc = [os.path.join(tmp, n) for n in "abc"]
        s = Sme([ARGS.sme])
        for text, path in ((c, fc), (b, fb), (a, fa)):
            s.ask(text=text, max=10)
            s.ask(cmd="save", file=path)            # the chat of the last request
        s.close()
        s = Sme([ARGS.sme])
        check(s.ask(cmd="load", file=fa)["ok"] and s.ask(cmd="load", file=fb)["ok"], "two files loaded")
        h = [s.ask(cmd="held", text=t) for t in (a, b)]
        check(all(d["same"] == d["n"] - 1 for d in h), "two loads: both chats held")
        check(s.ask(cmd="load", file=fc)["ok"], "a third load")
        h = [s.ask(cmd="held", text=t) for t in (a, b, c)]
        check(h[0]["same"] == h[0]["n"] - 1 and h[2]["same"] == h[2]["n"] - 1 and h[1]["same"] < 30,
              "it replaced the shorter chat: %s" % [(d["n"], d["same"]) for d in h])
        x = s.ask(text=c, max=10)
        f = Sme([ARGS.sme])
        y = f.ask(text=c, max=10)
        f.close()
        check(x["cached_n"] == x["prompt_n"] - 1 and x["tokens"] == y["tokens"], "loaded chat gives the same words")
        s.close()


def test_two_limits():
    """One long chat past the ring (about 3100 words): reading it takes a while."""
    long = chat(notes("blue box", 150) + "Count them.")
    far = chat(notes("blue box", 5) + "Which shelf is box number 3 on?")
    s = Sme([ARGS.sme])                             # -c 4096: both chats at most 6656 words
    n = s.ask(text=long, max=5)["prompt_n"]
    h = s.ask(cmd="held", text=far)
    check(n > 2560 and h["same"] == 0 and h["common"] > 40,
          "%d words held; %d in common but too far back to reuse" % (n, h["common"]))
    a = s.ask(text=far, max=20)
    h = s.ask(cmd="held", text=long)
    check(a["cached_n"] == 0 and h["same"] >= n - 1, "so it went to the other chat, the long one stays")
    s.ask(text=chat("Say only: yes."), max=50)
    check(s.ask(cmd="held", text=long)["same"] >= n - 1, "kept: a short answer fits beside it")
    s.ask(text=chat("Say only: no."), max=100000)
    check(s.ask(cmd="held", text=long)["same"] >= n - 1, "kept: a long answer was allowed, but a short one came")
    s.close()


def test_two_room():
    """Two chats that take more than the context and a little: the older one goes."""
    a, b = [chat(notes(t, 162) + "Count them.") for t in ("blue box", "red cup")]
    s = Sme([ARGS.sme])                             # -c 4096: both chats at most 6656 words
    n = s.ask(text=a, max=5)["prompt_n"]
    lines = []
    m = s.ask(text=b, max=5, lines=lines, **{"try": {"debug": 1}})["prompt_n"]
    h = [s.ask(cmd="held", text=t)["same"] for t in (a, b)]
    memory = [json.loads(x)["v"] for x in lines if '"memory"' in x]
    check(n + m > 6656 and h[0] < 64 and h[1] >= m - 1,
          "dropped: %d and %d words are too many together (%d bytes now)" % (n, m, memory[0]["kv_bytes"]))
    s.close()


def test_save():
    with tempfile.TemporaryDirectory() as tmp:
        for name, extra in (("en3", 40), ("long1", 30)):
            path = os.path.join(tmp, name)
            s = Sme([ARGS.sme])
            p = ref(name)["prompt"]
            a = s.ask(tokens=p, max=extra)
            check(s.ask(cmd="save", file=path)["ok"], "save " + name)
            follow = p + a["tokens"] + ref("nl1")["prompt"][1:]
            b = s.ask(tokens=follow, max=30)
            s.close()
            s = Sme([ARGS.sme])
            check(s.ask(cmd="load", file=path)["ok"], "load " + name)
            c = s.ask(tokens=follow, max=30)
            check(c["cached_n"] >= len(p) and b["tokens"] == c["tokens"],
                  "%s: saved and loaded chat gives the same words (%d words reused, %d bytes)" %
                  (name, c["cached_n"], os.path.getsize(path)))
            s.close()
        s = Sme([ARGS.sme])
        check(not s.ask(cmd="load", file=os.path.join(tmp, "none"))["ok"], "load of a missing file fails")
        check("error" in s.ask(tokens=[2] * 5000), "too long a request is refused")
        check("error" in s.ask(tokens=[-1]), "a wrong word number is refused")
        s.close()


def test_quiet():
    s = Sme([ARGS.sme])
    p = ref("nl1")["prompt"]
    a = s.ask(tokens=p, max=30)
    before = s.rss()
    check(s.ask(cmd="quiet")["ok"], "quiet")
    after = s.rss()
    check(s.ask(cmd="wake")["ok"], "wake")
    b = s.ask(tokens=p, max=30)
    check(a["tokens"] == b["tokens"] and after["VmRSS"] < before["VmRSS"] // 3,
          "quiet gives memory back (%d -> %d MB, peak %d MB, own %d MB), same words after wake" %
          (before["VmRSS"], after["VmRSS"], s.rss()["VmHWM"], s.rss()["RssAnon"]))
    s.close()


def test_list():
    sys.path.insert(0, os.path.join(HERE, "..", "small_moe", "app"))
    import wordlist
    # the word list is made from a GGUF; the phone model's source is none
    gguf = ARGS.list_from if phone_running else source_of(ARGS.model)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "list.txt")
        kept, total = wordlist.build(gguf, path, ["latin", "arabic"])
        allowed = set(int(x) for x in open(path).read().split())
        s = Sme([ARGS.sme], "-l", path, "-c", "4096")
        for name in ("en1", "nl1", "fa1"):
            r = ref(name)
            a = s.ask(tokens=r["prompt"], max=60, draft=0)
            b = s.ask(tokens=r["prompt"], max=60, draft=4)
            check(a["tokens"] == b["tokens"] and all(t in allowed or t < 256 for t in a["tokens"]),
                  "%s with the word list (%d of %d words): only listed words, helper on/off the same; "
                  "%d of 60 equal to llama.cpp" % (name, kept, total, same_words(a["tokens"], r["tokens"])))
        a = s.ask(tokens=ref("en1")["prompt"], max=20)
        s.ask(cmd="quiet")                      # and no "wake"
        b = s.ask(tokens=ref("en1")["prompt"], max=20)
        check(a["tokens"] == b["tokens"], "word list: a request after quiet without wake gives the same words")
        check(s.ask(cmd="list")["ok"], "back to all words")
        s.close()


def test_full():
    s = Sme([ARGS.sme])
    equal = total = 0
    for name in NAMES:
        p = ref(name)["prompt"]
        a = s.ask(tokens=p, max=80, draft=4)
        s.ask(tokens=ref("en1")["prompt"] if name != "en1" else ref("nl1")["prompt"], max=1)
        b = s.ask(tokens=p, max=80, draft=4, full=True)
        equal += a["tokens"] == b["tokens"]
        total += len(a["tokens"])
    check(equal == 8, "sketch and full output list: %d of 8 answers the same (%d words)" % (equal, total))
    s.close()


def test_stop():
    s = Sme([ARGS.sme])
    p = ref("en1")["prompt"]
    # what a fresh start writes (the phone model has its own words)
    expected = s.ask(tokens=p, max=30)["tokens"] if phone_running else ref("en1")["tokens"][:30]

    def send(**d):
        s.p.stdin.write(json.dumps(d) + "\n")
        s.p.stdin.flush()

    send(id=500, tokens=p, max=400)
    n = 0
    while n < 5:
        n += "token" in json.loads(s.p.stdout.readline())
    send(id=501, tokens=p, max=400)         # waits behind the first
    send(cmd="stop", id=501)                # cancelled before it starts
    send(cmd="stop", id=999)                # unknown: ignored
    send(cmd="stop", id=500)
    done = []
    while len(done) < 2:
        d = json.loads(s.p.stdout.readline())
        if d.get("done"):
            done.append(d)
    check(done[0]["id"] == 500 and done[0].get("stopped") and done[0]["n"] < 100,
          "stop ends a running answer (after %d words)" % done[0]["n"])
    check(done[1]["id"] == 501 and done[1].get("stopped") and done[1]["n"] == 0,
          "stop removes a waiting request")
    a = s.ask(tokens=p, max=30)
    check(a["tokens"] == expected, "after stop the next answer is right")
    s.close()


def test_think():
    """Thoughts are counted, nothing else: the engine never ends or changes them."""
    s = Sme([ARGS.sme])
    start = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHow many legs do three cats have?<turn|>\n<|turn>model\n"
    a = s.ask(text=start, max=400, draft=0)
    thought, _, answer = a["text"].partition("<channel|>")
    check(thought.startswith("<|channel>thought\n") and a["think_n"] > 20 and "12" in answer,
          "think: %d words of thought, answer %r" % (a.get("think_n", 0), answer[:60]))
    b = s.ask(text=start, max=400, draft=4)
    check((b["text"], b["think_n"]) == (a["text"], a["think_n"]), "think: the same with the helper")
    inside = s.ask(text=start + "<|channel>thought\nThree cats.", max=5, draft=0)
    check(inside["think_n"] == 5, "think: a text that ends inside a thought")
    off = s.ask(text=start.replace("<|think|>\n", ""), max=30, draft=0)
    check("think_n" not in off, "think: nothing without thoughts")
    s.close()


def test_choices():
    s = Sme([ARGS.sme])
    choices = [[{"text": '{"tool":"'}, {"one_of": ["HassTurnOn", "HassTurnOff"]}, {"text": '","name":"'},
                {"one_of": ["Kitchen Light", "Coffee Machine"]}, {"text": '"}'}],
               [{"text": '{"tool":"answer","text":"'}, {"string": 30}, {"text": '","n":'},
                {"int": [-9, 120]}, {"text": "}"}]]
    system = ("You control a smart home. Reply with one JSON object. Devices: Kitchen Light, Coffee Machine. "
              "Tools: HassTurnOn(name) switches on. HassTurnOff(name) switches off. answer(text, n) for everything else.")
    for i, q in enumerate(("Turn off the coffee machine.", "Turn on the kitchen light.",
                           'Say "hi" in Persian, with the quotes.', "Vertel iets over kaas.")):
        text = "<bos><|turn>system\n%s<turn|>\n<|turn>user\n%s<turn|>\n<|turn>model\n" % (system, q)
        a = s.ask(text=text, choices=choices, max=80)
        try:
            j = json.loads(a["text"])
        except ValueError:
            j = None
        ok = j is not None and a["complete"]
        if i < 2:
            ok = ok and j["tool"] == ("HassTurnOff", "HassTurnOn")[i] and \
                j["name"] == ("Coffee Machine", "Kitchen Light")[i]
        check(ok, "forced form: %s (%d passes, %d of %d words forced)" %
              (a["text"], a["passes"], a["forced_n"], a["n"]))
    bad = ([[{"int": [5, 1]}]], [[{"text": "a", "next": [0]}]], [[{"text": "a", "next": [2]}]],
           [[{"jump": []}]], [[{"jump": [1], "next": [1]}]], [[{"text": "a"}, {"jump": [1]}]])
    check(all("error" in s.ask(tokens=[2], choices=c) for c in bad), "%d wrong forms are refused" % len(bad))

    # two optional fields (the example in ENGINE.md)
    light = [{"text": '{"tool":"HassLightSet","args":{'}, {"jump": [2, 4, 8]},
             {"text": '"brightness":'}, {"int": [0, 100], "next": [6, 8]},
             {"text": '"kelvin":'}, {"int": [2000, 6500], "next": [8]},
             {"text": ',"kelvin":'}, {"int": [2000, 6500]}, {"text": "}}"}]
    system = "You control a lamp. Reply with one JSON object. Give only the settings the user asks for."
    for q, want in (("Turn the lamp to 40 percent.", {"brightness": 40}),
                    ("Make the light 3000 kelvin.", {"kelvin": 3000}),
                    ("Lamp at 70 percent and 2700 kelvin.", {"brightness": 70, "kelvin": 2700}),
                    ("Just switch the lamp, change nothing else.", {})):
        text = "<bos><|turn>system\n%s<turn|>\n<|turn>user\n%s<turn|>\n<|turn>model\n" % (system, q)
        a = s.ask(text=text, choices=[light], max=60)
        try:
            args = json.loads(a["text"])["args"]
        except ValueError:
            args = None
        # which fields it picks is the model's business, the form only has to hold
        check(args is not None and a["complete"] and set(args) <= {"brightness", "kelvin"},
              "optional fields: %s %s" % (a["text"], "" if args == want else "(asked %s)" % want))

    # three tools with 1500 names each
    names = ["%s lamp %d" % (r, i) for r in ("attic", "hall", "office") for i in range(500)]
    big = [[{"text": '{"tool":"%s","name":"' % t}, {"one_of": names}, {"text": '"}'}]
           for t in ("HassTurnOn", "HassTurnOff", "HassToggle")]
    for q, want in (("Turn off hall lamp 417.", ("HassTurnOff", "hall lamp 417")),
                    ("Turn on office lamp 88.", ("HassTurnOn", "office lamp 88"))):
        text = ("<bos><|turn>system\nReply with JSON for a smart home. Tools: HassTurnOn switches on, HassTurnOff switches off, "
                "HassToggle flips the state.<turn|>\n<|turn>user\n%s<turn|>\n<|turn>model\n" % q)
        a = s.ask(text=text, choices=big, max=60)
        try:
            j = json.loads(a["text"])
        except (ValueError, KeyError):
            j = {}
        check((j.get("tool"), j.get("name")) == want, "1500 names: %s (%d passes, %.2f s)" %
              (a.get("text"), a.get("passes", 0), a.get("write_s", 0)))

    wide = [[{"string": 9}, {"text": "x%d" % i}] for i in range(256)]
    wide = [t[:1] + [{"jump": list(range(2, 42))}] + [{"string": 9}] * 40 for t in wide]
    check("error" in s.ask(tokens=[2], choices=wide), "too many ways on is an error")
    s.close()


def test_values():
    """Attention values: a word gets the same numbers, bit for bit, whatever it
    is read with; "exact" (all in floats) can be switched on and off."""
    s = Sme([ARGS.sme])
    for name, p in (("short", ref("en1")["prompt"]), ("past the ring", ref("long1")["prompt"])):
        want = ref("en1")["tokens"][:4] + p[-4:]

        def numbers(words, **more):
            a = s.ask(tokens=words, max=1, draft=0, full=1, want=want, **more)
            return a["first_logprobs"], a["cached_n"]

        def fresh(**more):
            s.ask(tokens=ref("en2")["prompt"], max=1)     # forget the chat
            return numbers(p, **more)[0]

        whole = fresh()
        wrong, reused = [], 0
        # go back and read the last words again: alone, in twos and threes
        # (pieces with 2 heads), and more
        for rest in (1, 2, 3, 5, 9, 31, 33, 70):
            if rest >= len(p):
                continue
            s.ask(tokens=p[:-rest], max=1, draft=0)
            got, cached = numbers(p)
            reused += cached > 0
            if got != whole:
                wrong.append(rest)
        for back in (0, 1, 40):                             # rewinding
            back = min(back, len(p) // 2)
            numbers(p + ref("nl1")["prompt"][1:])
            got, cached = numbers(p[:len(p) - back])
            got, cached = numbers(p)
            reused += cached > 0
            if got != whole:
                wrong.append(-back)
        check(not wrong and reused, "%s: the same numbers in other batches and after rewinding "
              "(%d times from memory)%s" % (name, reused, wrong or ""))
        if name != "short":                             # once is enough
            continue
        exact = fresh(**{"try": {"exact": 1}})
        kept = fresh()
        off = fresh(**{"try": {"exact": 0}})
        gap = max(abs(a - b) for a, b in zip(exact, whole))
        check(kept == exact and off == whole,
              "%s: exact on and off (largest difference of the log chances %.3f)" % (name, gap))
    bad = [t for t in ({"exact": 2}, {"exact": -1}, {"exact": True})
           if "error" not in s.ask(tokens=[2], max=1, **{"try": t})]
    check(not bad, "bad values of exact are refused%s" % (bad or ""))
    s.close()


def test_cores():
    s = Sme([ARGS.sme])
    other = ref("en1")["prompt"]
    p = ref("long1")["prompt"][:90] + ref("en2")["prompt"][1:]
    first = None
    wrong = []
    for read_cap in (1, 2, 3, 4):
        for cap in (0, 1, 2, 3, 4):
            s.ask(tokens=other, max=1)              # so that everything is read again
            a = s.ask(tokens=p, max=24, **{"try": {"read_cap": read_cap, "cap": cap}})
            first = first or a["tokens"]
            if (a["tokens"] != first or a["read_cap"] != min(read_cap, a["read_cap"]) or
                    (cap and a["cap"] != min(cap, a["cap"])) or not 1 <= a["cap"] <= 4):
                wrong.append((read_cap, cap))
    check(not wrong, "read_cap 1-4 with cap 0-4: the same %d words%s" % (len(first), wrong or ""))
    kept = a["read_cap"], a["cap"]
    for guess in (0, 1, 2, 3, 4):
        a = s.ask(tokens=p, max=24, **{"try": {"guess": guess}})
        check(a["tokens"] == first and (a["draft_n"] > 0) == (guess > 0),
              "try guess %d: the same words (%d guesses)" % (guess, a["draft_n"]))
    for t in ({"tile_kb": 16, "prefetch": 0}, {"tile_kb": 512, "prefetch": 4096}, {"guess": -1}, {}):
        s.ask(tokens=other, max=1)
        a = s.ask(tokens=p, max=24, **{"try": t})
        check(a["tokens"] == first, "try %s: the same words" % json.dumps(t))
    bad = ({"cap": 5}, {"cap": -1}, {"cap": 1.5}, {"cap": "2"}, {"read_cap": 5}, {"tile_kb": 8},
           {"tile_kb": 1024}, {"prefetch": -1}, {"guess": 5}, {"speed": 1}, {"cap": True},
           {"cap": 1, "read_cap": 9}, {"debug": 2}, [], 3, "x", None)
    refused = [t for t in bad if "error" not in s.ask(tokens=other, max=1, **{"try": t})]
    check(not refused, "%d bad values of try are refused%s" % (len(bad), refused or ""))
    a = s.ask(tokens=other, max=5)
    check((a["read_cap"], a["cap"]) == kept, "a refused try changes nothing")
    parts = a["parts"]
    check(sorted(parts) == ["read", "write"] and
          all(sorted(x) == sorted(["matrix", "attention", "sketch", "exact", "helper", "words", "rest"])
              and all(v >= 0 for v in x.values()) for x in parts.values()) and
          abs(sum(parts["write"].values()) - 1000 * a["write_s"]) < 50 + 50 * a["write_s"],
          "done line: parts of reading and writing")
    s.close()
    test_values()


def test_debug():
    s = Sme([ARGS.sme])
    p = ref("long1")["prompt"][:90] + ref("en2")["prompt"][1:]
    other = ref("en1")["prompt"]
    keys = ["pass", "layers", "parts", "threads", "tune", "memory"]
    words = {}
    for debug in (0, 1, 0):
        s.ask(tokens=other, max=1)
        lines = []
        a = s.ask(tokens=p, max=40, lines=lines, **{"try": {"debug": debug}})
        words.setdefault(debug, []).append(a["tokens"])
        logs = [(len(x), json.loads(x)) for x in lines if '"debug"' in x]
        if not debug:
            check(not logs, "debug 0: no extra lines")
            continue
        check(sorted({d["debug"] for _, d in logs}) == sorted(keys) and max(n for n, _ in logs) <= 300,
              "debug 1: %d lines of all kinds, each at most 300 characters" % len(logs))
        v = {k: [d["v"] for _, d in logs if d["debug"] == k] for k in keys}
        for phase, total in (("read", a["read_s"]), ("write", a["write_s"])):
            n = next(x["n"] for x in v["pass"] if x.get("phase") == phase)
            layers = [x for x in v["layers"] if x["phase"] == phase]
            inside = sum(sum(x["ms"]) for x in layers)
            whole = layers[0]["pass_ms"]
            check(abs(inside + layers[0]["rest_ms"] - whole) <= 0.05 * whole + 2 and
                  abs(n * whole - 1000 * total) <= 50 * total + 20 and layers[0]["rest_ms"] > -0.05 * whole,
                  "%s: layers %.0f + rest %.1f = pass %.0f ms, %d passes" %
                  (phase, inside, layers[0]["rest_ms"], whole, n))
        share = v["threads"][0]["share"]
        check(abs(sum(share) - 100) < 0.5, "threads: shares add up to 100 %%: %s" % share)
        check(v["memory"][0]["ctx"] > len(p) and v["memory"][0]["pread_bytes"] > 0, "memory line")
    check(words[1][0] == words[0][0] == words[0][1], "debug 0 and 1: the same words")
    s.close()


# ---- the phone version of the model, $SME_PHONE_MODEL; skipped without it ----
PHONE_REF = os.environ.get("SME_PHONE_REF", "")          # the folder of its saved answers
phone_running = False


def phone_model():
    path = os.environ.get("SME_PHONE_MODEL")
    if not path or not os.path.exists(path):
        print("skip  no phone model ($SME_PHONE_MODEL)")
        return None
    return path


def phone_chats():
    path = os.path.join(PHONE_REF, "phone_ref.json")
    if not os.path.exists(path):
        print("skip  no %s" % path)
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def npz_floats(path, name):
    """One float32 array of a numpy .npz file and its shape."""
    with zipfile.ZipFile(path) as z:
        data = z.read(name + ".npy")
    head = 10 + int.from_bytes(data[8:10], "little")
    text = data[10:head].decode()
    assert "'<f4'" in text and "False" in text, text
    shape = [int(x) for x in text.split("(")[1].split(")")[0].split(",") if x.strip()]
    values = array.array("f")
    values.frombytes(data[head:])
    return values, shape


def test_phone_states():
    path = phone_model()
    npz = os.path.join(PHONE_REF, "ref_states.npz")
    if not path or not os.path.exists(npz):
        return
    ref_values, shape = npz_floats(npz, "states")
    size = shape[1] * shape[2]
    chat0 = phone_chats()[0]
    with tempfile.TemporaryDirectory() as tmp:
        dump = os.path.join(tmp, "states")
        os.environ["SME_STATES"] = dump
        s = Sme([ARGS.sme], model=path)
        del os.environ["SME_STATES"]
        a = s.ask(tokens=chat0["tokens"], max=1, draft=0)
        s.close()
        ours = array.array("f")
        with open(dump, "rb") as f:
            ours.frombytes(f.read())
    # ours: before layer 0, after every layer, after the last norm; the
    # reference has no state between the last layer and the norm
    records = len(ours) // size
    far = []
    for i in range(shape[0]):
        x = ours[(i if i < shape[0] - 1 else records - 1) * size:][:size]
        y = ref_values[i * size:][:size]
        far.append(math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)) / sum(q * q for q in y)))
    print("      distance per layer: " + " ".join("%.3f" % d for d in far))
    # the reference was computed in bfloat16; the official code in float32 is as
    # far from it as we are (up to 0.19)
    check(records == shape[0] + 1 and far[0] < 0.001 and far[1] < 0.05 and max(far) < 0.22,
          "phone: layer states near the reference (largest %.3f)" % max(far))
    check(a["tokens"] == chat0["words"][:1], "phone: first word of the state chat")


def test_phone_words():
    path = phone_model()
    chats = phone_chats()
    if not path or not chats:
        return
    s = Sme([ARGS.sme], model=path)
    first = sum(s.ask(tokens=r["tokens"], max=1, draft=0)["tokens"] == r["words"][:1] for r in chats)
    check(first == len(chats), "phone: first word right in %d of %d chats" % (first, len(chats)))
    # every place of the reference's answers on its own: the sketch and the whole list
    total = equal = same = 0
    gaps = []
    for r in chats:
        for k, word in enumerate(r["words"]):
            a, b = [s.ask(tokens=r["tokens"] + r["words"][:k], max=1, draft=0, full=full)["tokens"]
                    for full in (0, 1)]
            total += 1
            same += a == b
            if a == [word] or (not a and word in (1, 106)):
                equal += 1
            else:
                gaps.append(r["gap"][k])
    s.close()
    # the official code itself in float32 agrees with its bfloat16 run at 304 of 323
    check(equal >= 0.93 * total and max(gaps, default=0) < 1.5,
          "phone: %d of %d words as the reference; %d other ones where its two best were 0.3 or more "
          "apart (largest %.2f)" % (equal, total, sum(g >= 0.3 for g in gaps), max(gaps, default=0)))
    check(same >= 0.99 * total, "phone: sketch and whole list pick the same word at %d of %d" % (same, total))


def test_phone_rest():
    """The other groups again, with the phone model."""
    global phone_running
    path = phone_model()
    if not path:
        return
    normal, ARGS.model, phone_running = ARGS.model, path, True
    ARGS.list_from = source_of(normal)
    try:
        for name in ("helper", "reuse", "ring", "two", "two-stop", "two-save", "save", "quiet", "list", "stop", "think", "choices", "cores", "debug"):
            print("-- phone: " + name)
            globals()["test_" + name.replace("-", "_")]()
    finally:
        ARGS.model, phone_running = normal, False


def source_of(model):
    with open(model, "rb") as f:
        f.seek(8 + 16 * 4 + 4 * 4 + 6 * 8)
        return f.read(512).split(b"\0")[0].decode()


def test_arm():
    if not ARGS.arm:
        return
    qemu = os.environ.get("QEMU", "qemu-aarch64")
    r = ref("en1")
    q = json.dumps({"id": 1, "tokens": r["prompt"], "max": 8, "draft": 0})
    g = json.dumps({"id": 2, "tokens": ref("nl1")["prompt"], "max": 1})
    both = json.dumps({"id": 3, "tokens": r["prompt"], "max": 8, "draft": 4})
    out = subprocess.run([qemu, ARGS.arm, "run", ARGS.model, "-t", "4", "-c", "512"],
                         input="\n".join((q, g, both)) + "\n", capture_output=True, text=True,
                         timeout=1800).stdout
    got = {}
    for line in out.splitlines():
        d = json.loads(line)
        if d.get("token", -1) >= 0:
            got.setdefault(d["id"], []).append(d["token"])
    check(got.get(1) == r["tokens"][:8], "ARM under qemu: first 8 words as llama.cpp: %s" % got.get(1))
    check(got.get(3) == got.get(1), "ARM under qemu: helper on gives the same words")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sme", default=os.path.join(HERE, "..", "small_moe", "engine", "sme"))
    p.add_argument("--arm")
    p.add_argument("--data", default=DATA, help="the saved answers of this model")
    p.add_argument("--model", default=os.environ.get("SME_MODEL"), help="default: $SME_MODEL")
    p.add_argument("--only", default="refs,full,helper,reuse,ring,two,two-stop,two-save,two-limits,two-room,save,quiet,list,stop,think,choices,cores,debug,phone-states,phone-words,phone-rest,arm")
    ARGS = p.parse_args()
    if not ARGS.model:
        sys.exit("no model: give --model gemma.sme or set SME_MODEL")
    for name in ARGS.only.split(","):
        print("== " + name, flush=True)
        globals()["test_" + name.replace("-", "_")]()
    print("%d checks failed" % len(FAILED))
    sys.exit(1 if FAILED else 0)
