#!/usr/bin/env python3
"""A stand-in for `sme` in the app tests. It speaks the same JSON lines.

It writes what it was told into <out file>.log. Word "CRASH" in a request ends
it, "FAIL" gives an error line, "LONG" writes until stopped, "CALL" calls a tool,
"QUIET" writes nothing, "THINK" thinks before the answer unless it is held to a form
("NOCLOSE": and never closes the thought; "LETTERS": one letter a word), "TIMES" adds "cap" and "parts". "SLOWLIST" reads for a long time when asked for one word
(as the app does before it saves a tool list). "save" writes a file, "load"
reads it. Like the real engine it holds two chats, and "held" says what
they have of a text ("NOHELD" in it: the answer of an engine without "held").
"SLOW" says how far its reading is, "UNREADABLE" gives the error line of a
line that cannot be read. "FORGET" empties both chats. "LINGER" closes its output a moment before it ends. "try" is kept like the real engine does; with a fixed number of
guesses (the core test) the speeds depend on "cap" and "read_cap".
With "debug" on, debug lines come before the done line, one of them too long and
one with words in it. FAKE_CONVERT_FAIL=1 makes convert fail,
FAKE_CRASH=<file name> makes run end at once for that prepared file.

With "google" before the other arguments it stands in for google_run.py:
"prepare MODEL FOLDER" writes a cache file and ready.json (FAKE_GOOGLE_VERSION:
of another package), "run MODEL FOLDER -c MOST" needs that note, refuses "try"
and cannot save or load. It writes what it was told into <folder>.log.

The model with experts (a GGUF named "Ling..." and the helper "-"): convert
writes its header (engine/moe.h); run with "-m <MB>" takes {"cmd":"room"} at any
time, and its done lines say how many experts are in RAM. Like the real engine it
answers "wake" at once, loads in the background and says "warm" when that is over;
at its end it writes <model>.use.
"""
import json
import os
import queue
import struct
import sys
import threading
import time


# words a second by cores, for the core test
READ_SPEED = {1: 40, 2: 70, 3: 90, 4: 100, 0: 100}
WRITE_SPEED = {1: 5, 2: 10, 3: 9, 4: 8, 0: 9.9}


EXPERT, EXPERTS = 1327104, 2944
KNOBS = {"cap", "read_cap", "tile_kb", "prefetch", "guess", "debug", "exact", "loaders"}     # of "try"


def convert_moe(gguf, out):
    layers, table_off = 24, 4096
    head = struct.pack("<8s22I4f6Q", b"SMELNG1", layers, layers, *[0] * 20, *[0.0] * 4,
                       0, table_off, 0, 0, 0, os.path.getsize(gguf))
    with open(out, "wb") as f:
        names = json.dumps([os.path.basename(gguf), "-"]).encode()
        f.write((head.ljust(512, b"\0") + names).ljust(table_off, b"\0"))
        for i in range(layers):
            f.write(struct.pack("<48s4I2Q", b"%d.attn_q" % i, 1, 4, 32, 0, 16384 * (i + 1), 16384))
        f.truncate(16384 * (layers + 1))


def convert(gguf, helper, out):
    if os.environ.get("FAKE_CONVERT_FAIL"):
        sys.exit("convert: no luck")
    if helper == "-":
        return convert_moe(gguf, out)
    layers, table_off = (42 if "E4B" in os.path.basename(gguf) else 35), 1024
    head = struct.pack("<8s16I4f6Q", b"SMEG4v2", layers, layers, *[0] * 14, *[0.0] * 4,
                       table_off, 0, 0, 0, 0, os.path.getsize(gguf))
    with open(out, "wb") as f:
        names = json.dumps([os.path.basename(gguf), os.path.basename(helper)]).encode()
        f.write((head.ljust(512, b"\0") + names).ljust(table_off, b"\0"))     # the tests read the names
        for i in range(layers):
            f.write(struct.pack("<48s4I2Q", b"%d.attn_q" % i, 1, 4, 32, 0, 16384 * (i + 1), 16384))
        f.truncate(16384 * (layers + 1))


def prepare_google(source, folder):
    if os.environ.get("FAKE_CONVERT_FAIL"):
        sys.exit("prepare: no luck")
    st = os.stat(source)
    os.makedirs(folder, exist_ok=True)
    name = "%s_%d_%d.xnnpack_cache" % (os.path.basename(source), st.st_mtime_ns, st.st_size)
    with open(os.path.join(folder, name), "wb") as f:
        f.write(b"c" * 5000)
    with open(os.path.join(folder, "ready.json"), "w") as f:
        json.dump({"version": os.environ.get("FAKE_GOOGLE_VERSION", "0.21.0"), "size": st.st_size,
                   "mtime_ns": st.st_mtime_ns}, f)


def run(path, options, google=False):
    room = [0]          # MB for experts
    loading = []        # the timer of a load in the background
    out = threading.Lock()

    def line(data):
        with out:
            sys.stdout.write(json.dumps(data) + "\n")
            sys.stdout.flush()

    def say(**data):
        if data.get("done") and room[0]:
            data["experts"] = in_ram()
        if data.get("done") and knobs["debug"]:     # what the engine adds before "done"
            for kind, v in (("layers", {"read_ms": [1234.5] * 35, "write_ms": [1.5] * 35}),
                            ("pass", {"write": {"by_guess": [{"passes": i, "mean_ms": 100.5} for i in range(5)]}}),
                            ("parts", {"gb": 1.5, "secret": "hello", "Bad Key": 1, "list": [1, "there"]})):
                line({"id": data["id"], "debug": kind, "v": v})
        line(data)

    def note(data):
        with open(path + ".log", "a") as f:
            f.write(json.dumps(data) + "\n")

    def read():
        for line in sys.stdin:
            item = json.loads(line)
            if item.get("cmd") != "held":   # asked before every request; the tests read the rest
                note(item)
            lines.put(item)
        lines.put(None)

    if os.environ.get("FAKE_CRASH") and os.path.basename(path) == os.environ["FAKE_CRASH"]:
        sys.exit(4)         # an engine that cannot start with this model
    note({"args": options})
    moe = "-m" in options
    room[0] = int(options[options.index("-m") + 1]) if moe else 0

    def in_ram():
        return {"ram": min(EXPERTS, room[0] * 10 ** 6 // EXPERT), "loads": 3, "mb": 4.0, "wait_s": 0.1}
    lines = queue.Queue()
    threading.Thread(target=read, daemon=True).start()
    read_last = ""
    chats = ["", ""]        # the two chats' texts

    def size(text):
        return len(text) // 4 if "<|tool>" in text or "<tools>" in text else 20

    def found(text):
        """(chat, words it can reuse, words in common) for the chat with the longer beginning."""
        best = (0, 0, 0)
        for i, held in enumerate(chats):
            common = min(size(text) * len(os.path.commonprefix([held, text])) // max(1, len(text)),
                         size(text) - 1)
            same = common if size(held) - common <= 2048 else 0
            if held and (same, common) > best[1:]:
                best = (i, same, common)
        return best

    def shorter():
        return min((0, 1), key=lambda i: size(chats[i]) if chats[i] else 0)
    knobs = {"cap": 0, "read_cap": 0, "guess": -1, "debug": 0}
    while True:
        item = lines.get()
        if item is None:
            break
        if item.get("cmd") == "stop":       # never answered
            continue
        if "cmd" in item:
            if google and item["cmd"] in ("save", "load", "list", "room"):
                say(id=item.get("id"), cmd=item["cmd"], ok=False)
                continue
            ok = True
            ram = {}
            if item["cmd"] == "room":
                ok, room[0] = moe, item["mb"]
                ram = {"experts": in_ram()} if moe else {}
            if moe and item["cmd"] in ("wake", "preload", "quiet"):
                for timer in loading:
                    timer.cancel()
                ram = {"experts": {"ram": 0}}
                if item["cmd"] != "quiet":
                    loading.append(threading.Timer(0.2, lambda: say(cmd="warm", ok=True, experts=in_ram())))
                    loading[-1].start()
            if item["cmd"] == "save":
                with open(item["file"], "w", encoding="utf-8") as state:
                    state.write(read_last)
            elif item["cmd"] == "load":
                ok = os.path.exists(item["file"])
                if ok:
                    with open(item["file"], encoding="utf-8") as state:
                        chats[shorter()] = state.read()
            elif item["cmd"] == "held":
                ok = "NOHELD" not in item["text"]
                if ok:
                    _, same, common = found(item["text"])
                    say(id=item["id"], cmd="held", ok=True, n=size(item["text"]), same=same, common=common)
                    continue
            say(id=item.get("id"), cmd=item["cmd"], ok=ok, **ram)
            continue
        text, number = item["text"], item["id"]
        if google and "try" in item:
            say(id=number, error="try is not known here")
            continue
        if set(item.get("try", {})) - KNOBS:
            say(id=number, error="try knows " + ", ".join(sorted(KNOBS)))
            continue
        knobs.update(item.get("try", {}))
        if "UNREADABLE" in text:
            say(id=None, error="the line could not be read")
            continue
        if "LINGER" in text:
            os.close(1)
            time.sleep(0.3)
            os._exit(3)
        if "CRASH" in text:
            os._exit(3)
        if "FAIL" in text:
            say(id=number, error="too long")
            continue
        read_last = text
        best = found(text)
        chats[best[0] if best[1] >= 64 else shorter()] = text
        if "FORGET" in text:
            chats[:] = ["", ""]
        if knobs["guess"] >= 0 and not any(w in text for w in ("LONG", "FAIL", "CRASH")):
            count, words = len(text.split()), item["max"]
            say(id=number, token=1000, text="la ")
            say(id=number, done=True, prompt_n=count, cached_n=0, n=words,
                read_s=count / READ_SPEED[knobs["read_cap"]], write_s=words / WRITE_SPEED[knobs["cap"]],
                cap=knobs["cap"], read_cap=knobs["read_cap"])
            continue
        if "SLOWLIST" in text and item["max"] == 1:
            try:
                other = lines.get(timeout=3)
                while other and not (other.get("cmd") == "stop" and other.get("id") == number):
                    other = lines.get(timeout=3)
                say(id=number, done=True, prompt_n=size(text), cached_n=0, n=0, stopped=True)
                continue
            except queue.Empty:
                pass
        elif "SLOW" in text and "SLOWLIST" not in text:
            for done in (1, 2, 3, 4):
                say(id=number, read=done, of=4)
                time.sleep(0.2)
        words = ["Hello", " there", " سلام"][:item["max"]]      # an end word is never sent
        if "QUIET" in text:         # nothing to say
            words = []
        if "BADCALL" in text:       # does not fit the tool's schema
            words = ["Ok. ", "<|tool_call>", "call:light{level:999}", "<tool_call|>"]
        elif "CALL" in text:          # a tool call, cut into pieces
            words = ["Sure. ", "<|tool_call>", "call:light{name:<|\"|>desk", "<|\"|>,level:30}",
                     "<tool_call|>"]
        more = {}
        if moe and "CALL" in text:
            words = ["Sure.", "<tool_call>", "light\n<arg_key>name</arg_key>\n<arg_value>5</arg_value>\n",
                     "<arg_key>level</arg_key>\n<arg_value>30</arg_value>\n", "</tool_call>"]
        if moe and "THINK" in text and "choices" not in item:
            thought = ["<think>", "Let me", " see.", "</think>"]
            if text.endswith("<think>"):        # the prompt has opened it
                thought = thought[1:]
            words = thought + words
        elif "THINK" in text and "choices" not in item:
            thought = ["<|channel>", "thought\n", "Let me", " see.", "\n", "<channel|>"]
            if "NOCLOSE" in text:
                thought = thought[:4]
            if text.endswith("<|channel>thought\n"):    # the prompt has opened it
                thought = thought[2:]
            words = thought + words
            if "LETTERS" in text:
                controls = ("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>")
                words = [x for w in words for x in ([w] if w in controls else w)]
            words = words[:item["max"]]
            # counted as the engine does: the words after the opening one, the closing one too
            thinking, count = text.rfind("<|channel>") > text.rfind("<channel|>"), 0
            for w in words:
                count += thinking
                if w in ("<|channel>", "<channel|>"):
                    thinking = w == "<|channel>"
            more = {"think_n": count}
        if "LONG" in text:          # writes until told to stop
            count, stopped = 0, {}
            while count < 200:
                say(id=number, token=1000 + count, text="la ")
                count += 1
                try:
                    other = lines.get(timeout=0.05)
                except queue.Empty:
                    continue
                if other and other.get("cmd") == "stop" and other.get("id") == number:
                    stopped = {"stopped": True}
                    break
                if other and other.get("cmd") == "room":    # it acts at the next step
                    room[0] = other["mb"]
                    say(id=None, cmd="room", ok=True, experts=in_ram())
            say(id=number, done=True, prompt_n=20, cached_n=5, n=count, read_s=0.5, write_s=0.25,
                passes=3, draft_n=0, draft_ok=0, **stopped)
            continue
        for n, word in enumerate(words):
            say(id=number, token=1000 + n, text=word)
        if "TIMES" in text:         # what a newer engine adds, with things that must not be logged
            more = {**more, "cap": 2, "parts": {"read": {"matrix": 3.5, "note": "text"}, "write": {"attention": 1},
                                        "other": {"x": 1}}}
        say(**more, id=number, done=True, prompt_n=size(text), cached_n=5, n=len(words), read_s=0.5, write_s=0.25,
            passes=3, draft_n=4, draft_ok=2)

    if moe:
        for timer in loading:
            timer.cancel()
        time.sleep(0.05)
        with open(path + ".use", "wb") as f:
            f.write(b"used")


if __name__ == "__main__":
    if sys.argv[1] == "google":
        mode, source, folder = sys.argv[2:5]
        if mode == "prepare":
            prepare_google(source, folder)
        elif os.path.isfile(os.path.join(folder, "ready.json")) and os.path.isfile(source):
            run(folder, sys.argv[5:], google=True)
        else:
            sys.exit(4)
    elif sys.argv[1] == "convert":
        convert(*sys.argv[2:5])
    else:
        run(sys.argv[2], sys.argv[3:])
