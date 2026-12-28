"""Google's LiteRT-LM engine behind the lines of `sme run`, so that engine.py runs both alike.

    google_run.py prepare MODEL FOLDER      let the library write its cache, then ready.json
    google_run.py run MODEL FOLDER -c MOST  answer the JSON lines of stdin on stdout

FOLDER holds the library's cache. LITERT is the folder that has the package litert_lm.
The model reads exactly the words of the request's text. Nothing of a chat goes to
stdout or stderr, except in the lines of an answer.
"""
import collections
import glob
import json
import os
import random
import sys
import threading
import time

PACKAGE = "/usr/local/lib/litert"
BOS = "<bos>"                   # every session puts it in front by itself
THINK_OPEN, THINK_CLOSE = "<|channel>", "<channel|>"
THREADS = 4
STEP = 4096                     # contexts are loaded in steps of this
ANSWER = 1024                   # room for an answer that a context must have
AHEAD = 2048                    # and room for the chat to go on
# the library reads in blocks: it takes no last piece if less than this is free behind the text
ROOM = 128
SPARE = 16                      # words before the end of the context at which it grows
# words read at a time; "stop" is looked at between them. From 1024 on the library takes
# about 1.8 GB more memory to read, and it reads no faster.
READ = 512
USEFUL = 64                     # fewer words than this do not make it the same chat
ALL = 1 << 18                   # top_k without a limit: more words than the model has


def package_version(folder):
    """The version of the package in `folder`, as its own note says it."""
    for path in glob.glob(os.path.join(glob.escape(folder), "litert_lm_api-*.dist-info", "METADATA")):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
    raise RuntimeError("no version of the package in " + folder)


class Library:
    """The calls of the package that are used. tests/test_google_run.py has a stand-in."""

    def __init__(self, model, folder):
        package = os.environ.get("LITERT", PACKAGE)
        sys.path.insert(0, package)
        import ctypes
        import litert_lm
        from litert_lm import interfaces
        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        self.lm, self.interfaces, self.ctypes = litert_lm, interfaces, ctypes
        self.model, self.folder = model, folder
        self.version = package_version(package)

    def load(self, size):
        """An engine for chats of `size` words. It has tokenize, detokenize and close."""
        return self.lm.Engine(self.model, backend=self.interfaces.CPU(thread_count=min(THREADS, os.cpu_count())),
                              max_num_tokens=size, cache_dir=self.folder)

    def release(self):
        """Hand the memory of a closed engine back to the system; glibc would keep much of it."""
        self.ctypes.CDLL(None).malloc_trim(0)

    def session(self, engine, sampling):
        config = self.interfaces.SamplerConfig(temperature=sampling.temp, top_k=sampling.top_k,
                                               top_p=sampling.top_p, seed=sampling.seed)
        return engine.create_session(apply_prompt_template=False, sampler_config=config)

    def rewind(self, session, words):
        """Keep the first `words` words of what the session has read."""
        # The package has no method for this, the C library under it has. It counts
        # steps: one for each word, and one for the session's own start word.
        rewind = session._lib.litert_lm_session_rewind_to_step
        rewind.argtypes = [self.ctypes.c_void_p, self.ctypes.c_int]     # else the pointer is cut
        status = rewind(session._ptr, words + 1)
        if status:
            raise RuntimeError("rewind failed with status %d" % status)


# key: chats with the same one can go on in each other's session
Sampling = collections.namedtuple("Sampling", "key temp top_k top_p seed")


def sampling(request):
    temp, top_k = request.get("temp", 0), int(request.get("top_k", 64))
    top_p, seed = request.get("top_p", 0.95), request.get("seed")
    if temp == 0 or top_k == 1 or top_p == 0:       # always the surest word
        return Sampling((), 1.0, 1, 1.0, 1)
    key = (temp, top_k or ALL, top_p, seed)
    seed = random.randrange(1 << 31) if seed is None else int(seed) & 0x7fffffff
    return Sampling(key, temp, top_k or ALL, top_p, seed)


class Size:
    """How long the chats of the loaded engine may be. `most`: the context setting."""

    def __init__(self, most):
        self.most = most

    def step(self, words):
        return min(self.most, -(-words // STEP) * STEP)

    def want(self, words, max_words):
        return self.step(words + max(ROOM, min(max_words, ANSWER)) + AHEAD)

    def enough(self, size, words, max_words):
        """True if a prompt of `words` can be read at this size and its answer can start."""
        return size >= min(self.most, words + max(ROOM, min(max_words, ANSWER)))


class Source:
    """A text and its words, and the places where the text can be cut between two words."""

    def __init__(self, text, engine):
        self.text, self.engine = text, engine
        self.ids = engine.tokenize(text) if text else []

    def place(self, k):
        """Where word k starts in the text, or None if the two parts would not read the same."""
        if k in (0, len(self.ids)):
            return len(self.text) if k else 0
        head = self.engine.detokenize(self.ids[:k])
        if self.text.startswith(head) and self.engine.tokenize(self.text[len(head):]) == self.ids[k:]:
            return len(head)
        return None

    def cut(self, k):
        """The last word up to `k` at which the text can be cut."""
        while self.place(k) is None:
            k -= 1
        return k

    def pieces(self, start, size=READ):
        """(end, text) for each piece from word `start` (a cut) to the end of the text."""
        n, place = len(self.ids), self.place(start)
        while start < n:
            last = min(n, start + size)
            # The longest piece that fits, else the next longer one; all the rest always fits.
            for end in [*range(last, start, -1), *range(last + 1, n + 1)]:
                after = self.place(end)
                if after is None:
                    continue
                piece = self.text[place:after]
                if end == n or self.engine.tokenize(piece) == self.ids[start:end]:
                    break
            yield end, piece
            start, place = end, after


def common(a, b):
    """How many items two lists share at their beginning."""
    return len(os.path.commonprefix([a, b]))


class Chat:
    """A session and the words it has read."""

    def __init__(self, ids, key, session):
        self.ids, self.key, self.session = ids, key, session


class Chats:
    """The two chats that are kept, the one used longest ago first."""

    def __init__(self, rewind):
        self.rewind, self.held = rewind, []

    def take(self, ids, key, cut, new):
        """(chat, k) for a prompt `ids`: a chat that has read exactly its first k words.

        cut(k): the last word up to k that reading can start at. new(): an empty session.
        """
        # of two that share as much, the one used last: that one stays if the other has to go
        best = max((c for c in reversed(self.held) if c.key == key), key=lambda c: common(c.ids, ids),
                   default=None)
        # at least the last word is left to read: the answer is written after reading
        k = min(common(best.ids, ids), len(ids) - 1) if best else 0
        if k and k < USEFUL and 2 * k < len(best.ids):
            k = 0           # only the marks at the start, say
        k = cut(k) if k else 0
        if not k:
            chat = Chat([], key, new())
        elif 2 * (len(best.ids) - k) > len(best.ids):   # a short request must not lose a long chat
            chat = Chat(best.ids[:k], key, best.session.clone())
            self.rewind(chat.session, k)
        else:
            chat = best
            if k < len(chat.ids):
                self.rewind(chat.session, k)
                chat.ids = chat.ids[:k]
            self.held.remove(chat)
        if len(self.held) == 2:
            old = next(c for c in self.held if c is not best or not k)
            self.held.remove(old)
            old.session.close()
        self.held.append(chat)
        return chat, k

    def clear(self):
        for chat in self.held:
            chat.session.close()
        self.held = []


class Stops:
    """Holds back what may be the start of a stop text, and ends the answer before one."""

    def __init__(self, stops):
        self.stops = [s for s in stops if isinstance(s, str) and s]
        self.text, self.sent, self.start = "", 0, 0
        self.stopped = False

    def add(self, piece, answer=True):
        """What can be sent now. answer: False for a thought, where stop texts do not count."""
        self.text += piece
        if not answer:
            self.start = len(self.text)
        at = max(self.sent, self.start)
        end, hold = len(self.text), 0
        for stop in self.stops if answer else ():
            found = self.text.find(stop, at)
            if 0 <= found < end:
                end, self.stopped = found, True
            for n in range(min(len(stop) - 1, len(self.text) - at), hold, -1):
                if self.text.endswith(stop[:n]):
                    hold = n
                    break
        return self._send(end if self.stopped else end - hold)

    def rest(self):
        """What was held back, at the end of an answer that no stop text ended."""
        return "" if self.stopped else self._send(len(self.text))

    def _send(self, end):
        out = self.text[self.sent:end]
        self.sent = max(self.sent, end)
        return out


class Thoughts:
    """Follows the marks of thoughts, from the prompt into the answer."""

    def __init__(self, prompt):
        self.inside = prompt.rfind(THINK_OPEN) > prompt.rfind(THINK_CLOSE)

    def add(self, word):
        """True if the word belongs to a thought, or is one of its marks."""
        was = self.inside
        if word == THINK_OPEN:
            self.inside = True
        elif word == THINK_CLOSE:
            self.inside = False
        return was or self.inside


class Answer:
    """What is written for one request, and its numbers."""

    def __init__(self, request, text):
        self.number = request.get("id")
        self.max = max(0, int(request.get("max", 200)))
        self.sampling = sampling(request)
        self.stops = Stops(request.get("stop") or [])
        self.thoughts = Thoughts(text)
        self.n = self.think_n = 0
        self.prompt_n, self.cached_n = 0, None
        self.read_s = self.write_s = 0.0


class Runner:
    """Holds the engine and the chats, and answers."""

    def __init__(self, library, most, say, stopped):
        """say(line): write a dict. stopped(): True if the running request should end."""
        self.library, self.say, self.stopped = library, say, stopped
        self.size = Size(most)
        self.engine, self.loaded = None, 0
        self.chats = Chats(library.rewind)

    def load(self, size):
        self.unload()
        self.engine, self.loaded = self.library.load(size), size

    def unload(self):
        """Give everything back."""
        self.chats.clear()
        if self.engine:
            self.engine.close()
            self.library.release()
        self.engine, self.loaded = None, 0

    def wake(self):
        if not self.engine:
            self.load(self.size.step(1))

    def broke(self, error):
        """After an error of the library: say what, and start clean."""
        # not the message: it could quote the chat
        print("google_run: %s %s" % (type(error).__name__, getattr(error, "status_code", "")), file=sys.stderr,
              flush=True)
        self.unload()

    def held(self, text):
        """What a request with this text would find; None without an engine."""
        if not self.engine or not isinstance(text, str):
            return None
        ids = self.engine.tokenize(text.removeprefix(BOS))
        best = max((common(c.ids, ids) for c in self.chats.held), default=0)
        words = best + 1 if best else 0         # with the start word
        return {"n": len(ids) + 1, "same": min(words, len(ids)), "common": words}

    def answer(self, request):
        number = request.get("id")
        try:
            bad = self._answer(request)
        except Exception as e:
            self.broke(e)
            bad = "the engine could not answer"
        if bad:
            self.say({"id": number, "error": bad})

    def _answer(self, request):
        """None, or what is wrong with the request."""
        text = request.get("text")
        if not isinstance(text, str):
            return "no words to read"
        # half of a character pair cannot be read
        text = text.encode("utf-8", "replace").decode("utf-8").removeprefix(BOS)
        answer = Answer(request, text)
        self.wake()
        source = Source(text, self.engine)
        answer.prompt_n = len(source.ids) + 1
        if not source.ids:
            return "no words to read"
        if answer.prompt_n > self.size.most - ROOM:
            return "too many words for the context"
        if not self.size.enough(self.loaded, answer.prompt_n, answer.max):
            self.load(self.size.want(answer.prompt_n, answer.max))
            source = Source(text, self.engine)
        limit = min(answer.max, self.size.most - answer.prompt_n)
        while True:
            chat = self._read(source, answer)
            if not chat or not limit:
                break
            new = self._write(chat, answer, limit)
            if new is None:
                break
            # The context is full before the answer: a longer one reads it all again.
            text += new
            self.load(self.size.want(len(source.ids) + 1 + answer.n, answer.max))
            source = Source(text, self.engine)
        self._done(answer)
        return None

    def _read(self, source, answer):
        """The chat that has read the whole text, or None if stopped."""
        begun = time.monotonic()
        chat, k = self.chats.take(source.ids, answer.sampling.key, source.cut,
                                  lambda: self.library.session(self.engine, answer.sampling))
        if answer.cached_n is None:
            answer.cached_n = k + 1 if k else 0
        pieces = source.pieces(k)
        while not self.stopped():
            end, piece = next(pieces, (None, None))
            if end is None:
                break
            chat.session.run_prefill([piece])
            chat.ids = source.ids[:end]
            if end < len(source.ids):
                self.say({"id": answer.number, "read": end + 1, "of": len(source.ids) + 1})
        answer.read_s += time.monotonic() - begun
        return None if self.stopped() else chat

    def _write(self, chat, answer, limit):
        """Write on a clone of the chat. The text so far if the context must grow, else None."""
        begun = time.monotonic()
        session = chat.session.clone()      # a cancelled session cannot be used again
        held = len(chat.ids) + 1
        may_grow = self.loaded < self.size.most and held + limit - answer.n > self.loaded
        words, why = [], None
        for response in session.run_decode_stream():
            if why:
                continue        # cancelled: the stream has to run out
            word = response.texts[0]
            words.append(word)
            answer.n += 1
            thought = answer.thoughts.add(word)
            answer.think_n += thought
            self._text(answer, answer.stops.add(word, not thought))
            if answer.stops.stopped or answer.n >= limit or self.stopped():
                why = "end"
            elif may_grow and held + len(words) >= self.loaded - SPARE:
                why = "grow"
            if why:
                session.cancel_process()
        answer.write_s += time.monotonic() - begun
        if not why:     # the model ended it, or the context did
            ids = self.engine.tokenize("".join(words)) if words else []
            if may_grow and held + len(ids) >= self.loaded - SPARE:
                why = "grow"
            elif not answer.sampling.key or answer.sampling.key[-1] is None:
                # Keep what was written: the words that the next text will be split into. Not with
                # a seed: the session has drawn from it, a new request must start it again.
                same = common([self.engine.detokenize([i]) for i in ids], words)
                self.library.rewind(session, len(chat.ids) + same)
                chat.session.close()
                chat.session, chat.ids = session, chat.ids + ids[:same]
                return None
        session.close()
        return "".join(words) if why == "grow" else None

    def _text(self, answer, text):
        if text:
            self.say({"id": answer.number, "token": -1, "text": text})

    def _done(self, answer):
        self._text(answer, answer.stops.rest())
        done = {"id": answer.number, "done": True, "prompt_n": answer.prompt_n,
                "cached_n": answer.cached_n or 0, "n": answer.n, "read_s": round(answer.read_s, 3),
                "write_s": round(answer.write_s, 3)}
        if answer.think_n:
            done["think_n"] = answer.think_n
        if self.stopped():
            done["stopped"] = True
        self.say(done)

    def command(self, message):
        name, reply = message["cmd"], {"id": message.get("id"), "cmd": message["cmd"], "ok": False}
        try:
            if name == "held":
                found = self.held(message.get("text"))
                reply.update(found or {}, ok=found is not None)
            elif name == "quiet":
                self.unload()
                reply["ok"] = True
            elif name == "wake":
                self.wake()
                reply["ok"] = True
        except Exception as e:
            self.broke(e)
        self.say(reply)


class Inbox:
    """The lines of stdin, read by their own thread so that "stop" is seen at once."""

    def __init__(self, lines):
        self.ready = threading.Condition()
        self.waiting = collections.deque()      # [message, stopped before its turn]
        self.running, self.stop, self.ended = None, False, False
        threading.Thread(target=self._read, args=(lines,), daemon=True).start()

    def _read(self, lines):
        try:
            for line in lines:
                if line.strip():
                    self._take(line)
        finally:
            with self.ready:
                self.ended = True
                self.ready.notify()

    def _take(self, line):
        try:
            message = json.loads(line.decode("utf-8", "replace"))
        except (ValueError, RecursionError):
            message = None
        if not isinstance(message, dict):
            message = None
        with self.ready:
            if message and message.get("cmd") == "stop":       # no answer of its own
                number = message.get("id")
                if self.running and self.running.get("id") == number:
                    self.stop = True
                for entry in self.waiting:
                    if entry[0] and "cmd" not in entry[0] and entry[0].get("id") == number:
                        entry[1] = True
                return
            self.waiting.append([message, False])
            self.ready.notify()

    def next(self):
        """(message or None for a bad line, stopped already), or None at the end of stdin."""
        with self.ready:
            self.running = None
            self.ready.wait_for(lambda: self.waiting or self.ended)
            if self.ended:
                return None
            message, cancelled = self.waiting.popleft()
            self.running, self.stop = message, False
            return message, cancelled

    def stopped(self):
        return self.stop or self.ended


def serve(library, most, lines, out):
    """Answer until the end of stdin."""
    inbox = Inbox(lines)

    def say(line):
        out.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8", "replace"))
        out.flush()

    runner = Runner(library, most, say, inbox.stopped)
    try:
        for message, cancelled in iter(inbox.next, None):
            if message is None:
                say({"id": None, "error": "not a JSON object"})
            elif "cmd" in message:
                runner.command(message)
            elif cancelled:
                say({"id": message.get("id"), "done": True, "n": 0, "stopped": True})
            else:
                runner.answer(message)
    finally:
        runner.unload()


def prepare(library, folder):
    """One load with a small context writes the library's cache. ready.json comes last."""
    note = os.path.join(folder, "ready.json")
    os.makedirs(folder, exist_ok=True)
    for name in os.listdir(folder):     # nothing half written or of an older file stays
        if name.startswith("ready.json") or name.endswith(".xnnpack_cache"):
            os.remove(os.path.join(folder, name))
    st = os.stat(library.model)
    engine = library.load(STEP)
    session = library.session(engine, sampling({}))
    session.run_prefill(["a"])
    session.close()
    engine.close()
    if not any(n.endswith(".xnnpack_cache") and os.path.getsize(os.path.join(folder, n))
               for n in os.listdir(folder)):
        raise RuntimeError("the library wrote no cache")
    with open(note + ".part", "w") as f:
        json.dump({"version": library.version, "size": st.st_size, "mtime_ns": st.st_mtime_ns}, f)
    os.replace(note + ".part", note)


def main(argv):
    usage = "google_run.py prepare MODEL FOLDER | run MODEL FOLDER -c MOST"
    running = len(argv) == 5 and argv[0] == "run" and argv[3] == "-c" and argv[4].isdigit()
    if not running and not (len(argv) == 3 and argv[0] == "prepare"):
        print(usage, file=sys.stderr)
        return 2
    # stdout is for the answers: whatever the library prints goes to stderr
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        library = Library(argv[1], argv[2])
    except Exception as e:
        print("google_run: cannot load the LiteRT-LM library: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 1
    try:
        if running:
            serve(library, int(argv[4]), sys.stdin.buffer, out)
        else:
            prepare(library, argv[2])
    except BrokenPipeError:
        return 1            # nobody listens any more
    except Exception as e:
        print("google_run: %s: %s" % (type(e).__name__, e), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
