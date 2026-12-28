"""google_run.py with a stand-in for Google's library: no package and no model needed."""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "small_moe", "app")
sys.path.insert(0, APP)

import google_run  # noqa: E402

WORD = re.compile(r"<\|?[a-z_]+\|?>| ?\w+|.", re.S)
ASK = "<|turn>model\n"
FACE = "\U0001F600"             # read as two words; one of them alone is no letter


class Engine:
    """Words are letters and digits with the space before them, marks, or one other character."""

    def __init__(self, size):
        self.size, self.closed, self.words = size, False, []

    def _id(self, word):
        if word not in self.words:
            self.words.append(word)
        return self.words.index(word)

    def tokenize(self, text):
        out = []
        for word in WORD.findall(text):
            out += [self._id("half1"), self._id("half2")] if word == FACE else [self._id(word)]
        return out

    def detokenize(self, ids):
        text = "".join(self.words[i] for i in ids).replace("half1half2", FACE)
        return text.replace("half1", "\ufffd").replace("half2", "\ufffd")

    def close(self):
        self.closed = True


class Response:
    def __init__(self, word):
        self.texts = [word]


class Session:
    def __init__(self, library, engine, sampling, read=()):
        self.library, self.engine, self.sampling = library, engine, sampling
        self.read = list(read)          # word numbers, without the start word
        self.closed = self.cancelled = False

    def use(self):
        assert not (self.closed or self.cancelled or self.engine.closed), "a dead session is used"

    def clone(self):
        self.use()
        session = Session(self.library, self.engine, self.sampling, self.read)
        self.library.sessions.append(session)
        return session

    def run_prefill(self, texts):
        self.use()
        if self.library.fail:
            self.library.fail = False
            raise RuntimeError("secret words of the chat")
        ids = self.engine.tokenize(texts[0])
        self.library.prefills.append(len(ids))
        # as the library: it reads in blocks of 128, and one word stays free
        free = self.engine.size - 1 - len(self.read)
        assert free >= max(len(ids) + 1, -(-len(ids) // 128) * 128), "no room to read this"
        self.read += ids

    def run_decode_stream(self):
        self.use()
        self.library.asked.append(self.engine.detokenize(self.read))
        written = self.library.asked[-1].rpartition(ASK)[2]
        done = len(self.engine.tokenize(written))
        for word in self.library.reply[done:]:
            if self.cancelled or len(self.read) + 1 >= self.engine.size:
                return
            self.read += self.engine.tokenize(word)
            self.library.on_word()
            yield Response(word)

    def cancel_process(self):
        self.cancelled = True

    def close(self):
        self.closed = True


class Library:
    model = None
    version = "9.8.7"

    def __init__(self):
        self.engines, self.sessions, self.prefills, self.asked = [], [], [], []
        self.reply = [" Yes", ",", " sure", "."]
        self.fail = False
        self.on_word = lambda: None

    def load(self, size):
        self.engines.append(Engine(size))
        return self.engines[-1]

    def release(self):
        assert self.engines[-1].closed

    def session(self, engine, sampling):
        self.sessions.append(Session(self, engine, sampling))
        return self.sessions[-1]

    def rewind(self, session, words):
        session.use()
        assert words <= len(session.read), "rewound past what was read"
        del session.read[words:]

    def alive(self):
        return [s for s in self.sessions if not s.closed]


def words(n, word="word"):
    return " ".join("%s%d" % (word, i) for i in range(n))


class Case(unittest.TestCase):
    most = 16384

    def setUp(self):
        self.library, self.lines, self.stop = Library(), [], False
        self.runner = google_run.Runner(self.library, self.most, self.lines.append, lambda: self.stop)

    def ask(self, text, **fields):
        """(the answer's text, its done line)"""
        del self.lines[:]
        self.runner.answer(dict({"id": 1, "text": text, "max": 100, "temp": 0, "stop": []}, **fields))
        text = "".join(line.get("text", "") for line in self.lines)
        return text, self.lines[-1]

    def read_exactly(self):
        """What the model was asked with last, word for word."""
        return self.library.asked[-1]


class Parts(unittest.TestCase):
    def test_sampling(self):
        greedy = google_run.sampling({"temp": 0, "seed": 5})
        self.assertEqual(greedy.key, ())
        self.assertEqual(google_run.sampling({"temp": 1, "top_p": 0}).key, ())
        self.assertEqual(google_run.sampling({"temp": 1, "top_k": 1}).top_k, 1)
        free = google_run.sampling({"temp": 1, "top_k": 0, "top_p": 0.9})
        self.assertEqual((free.top_k, free.key[-1]), (google_run.ALL, None))
        self.assertEqual(free.key, google_run.sampling({"temp": 1, "top_k": 0, "top_p": 0.9}).key)
        seeded = google_run.sampling({"temp": 1, "seed": 2 ** 32 - 1})
        self.assertEqual((seeded.seed, seeded.key[-1]), (2 ** 31 - 1, 2 ** 32 - 1))

    def test_size(self):
        size = google_run.Size(32768)
        self.assertEqual(size.want(100, 500), 4096)
        self.assertEqual(size.want(11000, 4000), 16384)
        self.assertEqual(size.want(31000, 1024), 32768)
        self.assertEqual(google_run.Size(2048).want(10, 10), 2048)
        self.assertTrue(size.enough(4096, 3000, 4000))
        self.assertFalse(size.enough(4096, 4000, 200))
        self.assertFalse(size.enough(4096, 4000, 1))
        self.assertTrue(google_run.Size(4096).enough(4096, 3900, 2000))

    def test_stop_texts(self):
        stops = google_run.Stops(["END", ""])
        self.assertEqual(stops.add("one E"), "one ")
        self.assertEqual(stops.add("N"), "")
        self.assertEqual(stops.add("ow"), "ENow")
        self.assertEqual(stops.add(" xEND more"), " x")
        self.assertTrue(stops.stopped)
        self.assertEqual(stops.rest(), "")
        stops = google_run.Stops(["END"])
        self.assertEqual(stops.add("half EN"), "half ")
        self.assertEqual(stops.rest(), "EN")

    def test_stop_texts_do_not_count_in_thoughts(self):
        stops = google_run.Stops(["END"])
        self.assertEqual(stops.add("END E", answer=False), "END E")
        self.assertEqual(stops.add("ND"), "ND")
        self.assertFalse(stops.stopped)

    def test_thoughts(self):
        thoughts = google_run.Thoughts("<|turn>model\n")
        self.assertEqual([thoughts.add(w) for w in ["<|channel>", "hm", "<channel|>", "Yes"]],
                         [True, True, True, False])
        self.assertTrue(google_run.Thoughts("x<channel|><|channel>thought\n").add("so"))

    def test_text_is_cut_only_between_words(self):
        engine = Engine(100)
        source = google_run.Source("ab " + FACE + " cd ef", engine)
        half = source.ids.index(engine._id("half2"))
        self.assertIsNone(source.place(half))
        self.assertEqual(source.cut(half), half - 1)
        for size in (1, 2, 3, 100):
            pieces = list(source.pieces(0, size))
            self.assertEqual("".join(text for _, text in pieces), source.text)
            self.assertEqual([i for _, text in pieces for i in engine.tokenize(text)], source.ids)
            self.assertEqual(pieces[-1][0], len(source.ids))


class Chats(Case):
    def test_the_next_turn_reads_only_what_is_new(self):
        first = "<bos>" + words(50) + ASK
        text, done = self.ask(first)
        self.assertEqual((text, done["n"], done["cached_n"]), (" Yes, sure.", 4, 0))
        self.assertEqual(done["prompt_n"], len(self.library.engines[0].tokenize(first[5:])) + 1)
        self.assertEqual(self.read_exactly(), first[5:])
        second = first + " Yes, sure.<turn|>\nand now?" + ASK
        del self.library.prefills[:]
        _, done = self.ask(second)
        self.assertEqual(self.read_exactly(), second[5:])
        self.assertEqual(done["cached_n"] - 1, done["prompt_n"] - 1 - sum(self.library.prefills))
        self.assertLess(sum(self.library.prefills), 12)
        self.assertEqual(len(self.library.alive()), 1)

    def test_the_same_again_reads_the_last_word(self):
        self.ask(words(20) + ASK)
        _, done = self.ask(words(20) + ASK)
        self.assertEqual(done["cached_n"], done["prompt_n"] - 1)
        self.assertEqual(self.read_exactly(), words(20) + ASK)

    def test_a_short_request_keeps_the_long_chat(self):
        head = "system " + words(5, "s")
        long = head + words(200) + ASK
        self.ask(long)
        self.ask(head + "short" + ASK)
        self.assertEqual(self.read_exactly(), head + "short" + ASK)
        self.assertEqual(len(self.library.alive()), 2)
        _, done = self.ask(long)
        self.assertEqual(done["cached_n"], done["prompt_n"] - 1)
        self.assertEqual(self.read_exactly(), long)

    def test_a_third_chat_takes_the_place_of_the_oldest(self):
        for name in ("a", "b", "c"):
            self.ask(words(10, name) + ASK)
        self.assertEqual(len(self.library.alive()), 2)
        self.assertEqual(self.ask(words(10, "b") + ASK)[1]["cached_n"] > 0, True)
        self.assertEqual(self.ask(words(10, "a") + ASK)[1]["cached_n"], 0)

    def test_only_a_shared_start_does_not_count(self):
        for name in ("a", "b"):
            self.ask("x " + words(200, name) + ASK)
        _, done = self.ask("x " + words(200, "c") + ASK)
        self.assertEqual(done["cached_n"], 0)
        self.assertGreater(self.ask("x " + words(200, "b") + ASK)[1]["cached_n"], 200)

    def test_of_two_that_share_as_much_the_newer_stays(self):
        head = words(100, "s")
        for name in ("a", "b"):
            self.ask(head + words(200, name) + ASK)
        self.ask(head + "short" + ASK)
        self.assertGreater(self.ask(head + words(200, "b") + ASK)[1]["cached_n"], 300)

    def test_an_edited_chat_is_rewound(self):
        self.ask(words(100) + ASK)
        edited = words(90) + " other" + ASK
        _, done = self.ask(edited)
        self.assertEqual(self.read_exactly(), edited)
        self.assertGreater(done["cached_n"], 80)

    def test_another_sampler_reads_anew(self):
        self.ask(words(10) + ASK)
        _, done = self.ask(words(10) + ASK, temp=1)
        self.assertEqual(done["cached_n"], 0)

    def test_with_a_seed_what_was_written_is_not_kept(self):
        self.ask(words(10) + ASK, temp=1, seed=3)
        held = self.library.alive()
        self.assertEqual(len(held), 1)
        self.assertEqual(held[0].engine.detokenize(held[0].read), words(10) + ASK)

    def test_held(self):
        self.assertIsNone(self.runner.held("a"))
        self.ask(words(10) + ASK)
        found = self.runner.held("<bos>" + words(10) + " and more")
        self.assertEqual(found["same"], found["common"])
        self.assertLess(found["common"], found["n"])
        self.assertGreater(found["common"], 10)
        self.assertEqual(self.runner.held("other")["common"], 0)


class Writing(Case):
    def test_max_and_stop_text_keep_the_prompt_only(self):
        for fields, answer, n in (({"max": 2}, " Yes,", 2), ({"stop": [" sure"]}, " Yes,", 3)):
            text, done = self.ask(words(10) + ASK, **fields)
            self.assertEqual((text, done["n"], "stopped" in done), (answer, n, False))
            held, = self.library.alive()
            self.assertEqual(held.engine.detokenize(held.read), words(10) + ASK)

    def test_max_0_only_reads(self):
        text, done = self.ask(words(10) + ASK, max=0)
        self.assertEqual((text, done["n"], self.library.asked), ("", 0, []))

    def test_thought_words_are_counted(self):
        self.library.reply = ["<|channel>", "hm", "<channel|>", "Yes"]
        self.assertEqual(self.ask("a" + ASK)[1]["think_n"], 3)

    def test_stop_while_writing(self):
        def stop():
            self.stop = True
        self.library.on_word = stop
        text, done = self.ask(words(10) + ASK)
        self.assertEqual((text, done["n"], done["stopped"]), (" Yes", 1, True))
        self.stop, self.library.on_word = False, lambda: None
        self.assertEqual(self.ask(words(10) + ASK)[0], " Yes, sure.")

    def test_only_what_splits_the_same_is_kept(self):
        self.library.reply = [" a", " b", "c", " d"]       # "b" and "c" read as one word
        self.ask("x" + ASK)
        held, = self.library.alive()
        self.assertEqual(held.engine.detokenize(held.read), "x" + ASK + " a")


class Reading(Case):
    def test_a_long_text_is_read_in_pieces(self):
        _, done = self.ask(words(3000) + ASK)
        reads = [line["read"] for line in self.lines if "read" in line]
        self.assertEqual(reads, [google_run.READ * i + 1 for i in range(1, len(reads) + 1)])
        self.assertEqual(len(reads), 5)
        self.assertEqual(max(self.library.prefills), google_run.READ)
        self.assertEqual(self.read_exactly(), words(3000) + ASK)

    def test_stop_while_reading_keeps_what_was_read(self):
        say = self.runner.say

        def stopping(line):
            say(line)
            self.stop = "read" in line
        self.runner.say = stopping
        _, done = self.ask(words(3000) + ASK)
        self.assertEqual((done["n"], done["stopped"], self.library.prefills), (0, True, [google_run.READ]))
        self.stop, self.runner.say = False, say
        _, done = self.ask(words(3000) + ASK)
        self.assertEqual(done["cached_n"], google_run.READ + 1)
        self.assertEqual(self.read_exactly(), words(3000) + ASK)


class Context(Case):
    def test_it_grows_for_a_longer_prompt_and_never_shrinks(self):
        self.ask("a" + ASK)
        self.ask(words(5000) + ASK)
        self.ask("b" + ASK)
        self.assertEqual([e.size for e in self.library.engines], [4096, 8192])
        self.assertTrue(self.library.engines[0].closed)

    def test_it_grows_in_the_middle_of_an_answer(self):
        self.library.reply = [" r%d" % i for i in range(3000)]
        text, done = self.ask(words(1500) + ASK, max=3000)
        self.assertEqual(text, "".join(self.library.reply))
        self.assertEqual(done["n"], 3000)
        self.assertEqual(done["cached_n"], 0)
        self.assertEqual([e.size for e in self.library.engines], [4096, 8192])
        self.assertTrue(self.read_exactly().startswith(words(1500) + ASK + " r0 r1 "))

    def test_the_longest_context_ends_the_answer(self):
        self.runner = google_run.Runner(self.library, 2048, self.lines.append, lambda: False)
        self.library.reply = [" r%d" % i for i in range(3000)]
        _, done = self.ask(words(500) + ASK, max=3000)
        self.assertEqual(done["n"], 2048 - done["prompt_n"])
        self.assertEqual([e.size for e in self.library.engines], [2048])

    def test_a_prompt_that_nearly_fills_the_context(self):
        self.runner = google_run.Runner(self.library, 2048, self.lines.append, lambda: False)
        head = words(2048 - google_run.ROOM - 5)
        _, done = self.ask(head + ASK, max=1)
        self.assertEqual((done["n"], done["prompt_n"] <= 2048 - google_run.ROOM), (1, True))
        self.ask(head + words(8) + ASK)
        self.assertEqual(self.lines, [{"id": 1, "error": "too many words for the context"}])

    def test_too_long(self):
        self.runner = google_run.Runner(self.library, 2048, self.lines.append, lambda: False)
        self.ask(words(2100))
        self.assertEqual(self.lines, [{"id": 1, "error": "too many words for the context"}])
        self.ask("")
        self.assertEqual(self.lines, [{"id": 1, "error": "no words to read"}])

    def test_quiet_gives_back_and_wake_loads_small(self):
        self.ask(words(3000) + ASK)
        self.runner.command({"cmd": "quiet"})
        self.assertEqual(self.library.alive(), [])
        self.assertTrue(self.library.engines[-1].closed)
        self.runner.command({"cmd": "wake", "id": 7})
        self.assertEqual(self.lines[-1], {"id": 7, "cmd": "wake", "ok": True})
        self.assertEqual(self.library.engines[-1].size, 4096)
        self.assertEqual(self.ask(words(3000) + ASK)[1]["cached_n"], 0)

    def test_commands_it_cannot_do(self):
        for name in ("save", "load", "list", "room", "held"):
            self.runner.command({"cmd": name, "id": 2})
            self.assertEqual(self.lines[-1], {"id": 2, "cmd": name, "ok": False})

    def test_an_error_leaves_a_clean_state_and_says_nothing_of_the_chat(self):
        self.ask("a" + ASK)
        self.library.fail = True
        err, sys.stderr = sys.stderr, io.StringIO()
        try:
            self.ask("b" + ASK)
            said = sys.stderr.getvalue()
        finally:
            sys.stderr = err
        self.assertEqual(self.lines, [{"id": 1, "error": "the engine could not answer"}])
        self.assertIn("RuntimeError", said)
        self.assertNotIn("secret", said)
        self.assertEqual(self.library.alive(), [])
        self.assertEqual(self.ask("b" + ASK)[0], " Yes, sure.")


class Pipe(unittest.TestCase):
    """serve(): the lines in and out, with stdin as a real pipe."""

    def setUp(self):
        self.library = Library()
        read, write = os.pipe()
        self.stdin = os.fdopen(write, "wb")
        lines = os.fdopen(read, "rb")
        read, write = os.pipe()
        out = os.fdopen(write, "wb")
        self.stdout = os.fdopen(read, "rb")
        self.thread = threading.Thread(target=google_run.serve, args=(self.library, 8192, lines, out),
                                       daemon=True)
        self.thread.start()
        for f in (self.stdin, lines, out, self.stdout):
            self.addCleanup(f.close)

    def send(self, *messages):
        for m in messages:
            self.stdin.write((m if isinstance(m, str) else json.dumps(m)).encode() + b"\n")
        self.stdin.flush()

    def until(self, key):
        while True:
            line = json.loads(self.stdout.readline())
            if key in line:
                return line

    def test_stop_for_the_running_and_a_waiting_request_and_the_end(self):
        running, go = threading.Event(), threading.Event()

        def wait():
            running.set()
            go.wait(5)
        self.library.on_word = wait
        self.send({"id": 1, "text": "a" + ASK, "max": 9, "temp": 0})
        self.assertTrue(running.wait(5))
        self.send({"id": 2, "text": "b" + ASK}, {"cmd": "stop", "id": 2}, {"cmd": "stop", "id": 1}, "not json")
        threading.Timer(0.2, go.set).start()
        done = self.until("done")
        self.assertEqual((done["id"], done["n"], done["stopped"]), (1, 1, True))
        self.assertEqual(self.until("done"), {"id": 2, "done": True, "n": 0, "stopped": True})
        self.assertEqual(self.until("error"), {"id": None, "error": "not a JSON object"})
        self.stdin.close()
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue(self.library.engines[0].closed)


class Program(unittest.TestCase):
    def test_prepare_writes_the_note_last(self):
        with tempfile.TemporaryDirectory() as folder:
            model = os.path.join(folder, "model")
            cache = os.path.join(folder, "cache")
            with open(model, "w") as f:
                f.write("abc")
            library = Library()
            library.model = model
            os.mkdir(cache)
            old = os.path.join(cache, "old.xnnpack_cache")
            open(old, "w").close()
            self.assertRaises(RuntimeError, google_run.prepare, library, cache)    # no cache written
            self.assertEqual(os.listdir(cache), [])

            def load(size):
                with open(os.path.join(cache, "new.xnnpack_cache"), "w") as f:
                    f.write("x")
                return Library.load(library, size)
            library.load = load
            google_run.prepare(library, cache)
            with open(os.path.join(cache, "ready.json")) as f:
                note = json.load(f)
            self.assertEqual(note, {"version": "9.8.7", "size": 3,
                                    "mtime_ns": os.stat(model).st_mtime_ns})

    def test_the_version_is_the_packages_own(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertRaises(RuntimeError, google_run.package_version, folder)
            info = os.path.join(folder, "litert_lm_api-1.2.3.dist-info")
            os.mkdir(info)
            with open(os.path.join(info, "METADATA"), "w") as f:
                f.write("Metadata-Version: 2.4\nName: litert-lm-api\nVersion: 1.2.3\n")
            self.assertEqual(google_run.package_version(folder), "1.2.3")

    def test_without_the_package_it_says_so_and_fails(self):
        with tempfile.TemporaryDirectory() as folder:      # an empty one: no package
            p = subprocess.run([sys.executable, os.path.join(APP, "google_run.py"), "run", "m", "f", "-c", "4096"],
                               input=b"", capture_output=True, timeout=30,
                               env=dict(os.environ, LITERT=folder, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual((p.returncode, p.stdout), (1, b""))
        self.assertIn(b"cannot load the LiteRT-LM library", p.stderr)


if __name__ == "__main__":
    unittest.main()
