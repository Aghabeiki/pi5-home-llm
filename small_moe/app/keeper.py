"""Keeps the engine's memory of a long tool list in one file.

Reading a long list takes a Pi many seconds. The engine can write what it has
read to a file ({"cmd":"save"}) and take it back later ({"cmd":"load"}). This
module decides when; engine.py talks to the engine. It keeps only the
"beginning" of a request: the system text and the tools, everything before the
first user message.

All methods except status() and delete() are called by the engine thread.
"""
import collections
import hashlib
import json
import os
import shutil
import threading
import time

STATE, NOTE = "toollist.state", "toollist.json"
SHORT = 900             # letters; a shorter beginning is not worth a file
GAIN = 300              # words; a load must save at least this many
REACH = 2000            # words the engine can go back from the end of what it holds (2048 exactly)
BETWEEN = 1800          # seconds between two writes for different beginnings
CHANGING = 5            # this many new beginnings in a row: stop writing
RETRY = 60              # seconds after a failed try
SPACE = 300 * 10 ** 6   # free bytes wanted before writing

CHANGES = ("The text before your question changes in every request, so the tool list is not kept "
           "and is read again each time.")


def _key(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def reusable(held, words, total, text):
    """How many words of `text` the engine need not read if it holds `held`.

    words: how many words `held` is. total: all words the engine holds, with
    the answer it wrote after them.
    """
    if not held or not words:
        return 0
    same = words * len(os.path.commonprefix([held, text])) // len(held)
    return same if total - same <= REACH else 0


class Keeper:
    def __init__(self, folder, stamp, enabled=lambda: True, memory=lambda: "working", clock=time.time):
        """stamp(): what the saved memory depends on (model file, engine), or None."""
        self.state = os.path.join(folder, STATE)
        self.part = self.state + ".part"
        self.note_file = os.path.join(folder, NOTE)
        self.stamp, self.enabled, self.memory, self.clock = stamp, enabled, memory, clock
        self.lock = threading.Lock()
        self.forget()                           # what the engine's memory holds now
        self.candidate = None                   # the beginning of the last request with tools
        self.recent = collections.deque(maxlen=8)
        self.new_in_a_row = 0
        self.wait_until = 0.0
        self.small = None                       # key of a beginning that proved too short
        self.reading = False
        self.note = self._read_note()
        _remove(self.part)

    # ---- the files ----

    def _read_note(self):
        try:
            with open(self.note_file) as f:
                n = json.load(f)
            if (isinstance(n, dict) and isinstance(n["text"], str) and n["key"] == _key(n["text"])
                    and type(n["words"]) is int and type(n["bytes"]) is int
                    and type(n["written"]) in (int, float)):
                return n
        except (OSError, ValueError, KeyError, RecursionError):
            pass
        return None

    def valid(self):
        """True if the saved file can be loaded into this engine with this model."""
        n = self.note
        if not n:
            return False
        try:
            return os.path.getsize(self.state) == n["bytes"] and n.get("stamp") == self.stamp()
        except OSError:
            return False

    def delete(self):
        with self.lock:
            for path in (self.note_file, self.state, self.part):
                _remove(path)
            self.note, self.candidate = None, None

    # ---- what the engine holds ----

    def forget(self):
        self.held, self.held_words, self.total = "", 0, 0

    def read(self, text, words, written=0):
        self.held, self.held_words, self.total = text, words, words + written

    def wanted_load(self, text=None):
        """The file to load before a request with this text (None: after a start), or None."""
        if not self.enabled() or self.memory() == "danger" or not self.valid():
            return None
        saved, words = self.note["text"], self.note["words"]
        text = saved if text is None else text
        gain = reusable(saved, words, words, text) - reusable(self.held, self.held_words, self.total, text)
        return self.state if gain >= GAIN else None

    def loaded(self, ok):
        if ok:
            self.read(self.note["text"], self.note["words"])
        else:                   # broken: it is made again when the engine is idle
            self.forget()
            _remove(self.state)

    # ---- saving ----

    def seen(self, beginning):
        """A request with this beginning (system text and tools) was answered."""
        if not beginning or len(beginning) < SHORT:
            return
        key = _key(beginning)
        if key in self.recent:
            self.new_in_a_row = 0
        else:
            self.recent.append(key)
            before = self.new_in_a_row
            self.new_in_a_row = min(before + 1, CHANGING)
            if before < CHANGING <= self.new_in_a_row:
                print(CHANGES, flush=True)
        self.candidate = beginning

    def due(self):
        """The beginning that should be read and saved now, or None."""
        if not self.enabled():
            if self.note or os.path.exists(self.state):
                self.delete()
            return None
        if self.memory() != "working" or self.clock() < self.wait_until:
            return None
        if self.new_in_a_row >= CHANGING:
            return None
        note = self.note
        # without a request yet: make an out-of-date file again (new model or engine)
        text = self.candidate or (note and note["text"])
        if not text or self.stamp() is None or _key(text) == self.small:
            return None
        if note:
            if _key(text) == note["key"]:
                if self.valid():
                    return None
            elif 0 <= self.clock() - note["written"] < BETWEEN:
                return None
        try:
            if shutil.disk_usage(os.path.dirname(self.state)).free < SPACE:
                return None
        except OSError:
            return None
        return text

    def failed(self, wait=RETRY):
        _remove(self.part)
        self.wait_until = self.clock() + wait

    def wrote(self, text, words):
        """The engine wrote self.part for this beginning."""
        if words < GAIN:
            self.small = _key(text)
            return _remove(self.part)
        with self.lock:
            try:
                size = os.path.getsize(self.part)
                os.chmod(self.part, 0o600)
                _sync(self.part)
                _remove(self.note_file)     # never a note beside a file it does not describe
                os.replace(self.part, self.state)
                note = {"key": _key(text), "words": words, "bytes": size, "stamp": self.stamp(),
                        "written": self.clock(), "text": text}
                with open(os.open(self.note_file + ".tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
                          "w") as f:
                    json.dump(note, f)
                os.replace(self.note_file + ".tmp", self.note_file)
                self.note = note
            except OSError as e:
                print("tool list: %s" % e, flush=True)
                self.failed(BETWEEN)

    # ---- the dashboard ----

    def status(self):
        with self.lock:
            out = {"on": self.enabled(), "words": None, "bytes": 0, "age_s": 0,
                   "reading": self.reading, "problem": ""}
            if not out["on"]:
                return out
            if self.new_in_a_row >= CHANGING:
                out["problem"] = CHANGES
            if self.valid():
                out.update(words=self.note["words"], bytes=self.note["bytes"],
                           age_s=max(0, int(self.clock() - self.note["written"])))
            return out


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
