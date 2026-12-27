"""Keeps the engine's memory of a long tool list in one file.

Reading a long list takes a Pi many seconds. The engine can write what it has
read to a file ({"cmd":"save"}) and take it back later ({"cmd":"load"}). This
module decides when; engine.py talks to the engine. It keeps only the
"beginning" of a request: the system text and the tools, everything before the
first user message.

All methods except status() and delete() are called by the engine thread; with the
list turned off the app's own look at memory calls due(), which then only deletes.
"""
import collections
import hashlib
import json
import os
import shutil
import threading
import time

STATE, NOTE = "toollist.state", "toollist.json"


def names(model):
    """The file and its note; a model has its own pair."""
    return ("toollist.%s.state" % model, "toollist.%s.json" % model) if model else (STATE, NOTE)


def take_over(folder, models):
    """The one pair of older versions becomes that of the model it was made with."""
    state, note = os.path.join(folder, STATE), os.path.join(folder, NOTE)
    try:
        with open(note) as f:
            model = json.load(f)["stamp"][-1]
    except (OSError, ValueError, LookupError, TypeError, RecursionError):
        model = None
    try:
        if isinstance(model, str) and model in models:
            new_state, new_note = names(model)
            os.replace(state, os.path.join(folder, new_state))
            os.replace(note, os.path.join(folder, new_note))
    except OSError:
        pass
    _remove(state)          # of no known model: it could never be loaded
    _remove(note)
SHORT = 900             # letters; a shorter beginning is not worth a file
GAIN = 300              # words; a load must save at least this many
BACK = 2048             # words the engine can go back from the end of what it holds (Gemma)
SPARE = 48              # of them not counted on: the number of common words is an estimate
BETWEEN = 1800          # seconds between two writes for different beginnings
CHANGING = 5            # this many new beginnings in a row: stop writing
RETRY = 60              # seconds after a failed try
SPACE = 300 * 10 ** 6   # free bytes wanted before writing

CHANGES = ("The text before your question changes in every request, so the tool list is not kept "
           "and is read again each time.")


def _key(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def reusable(saved, words, text, back=BACK):
    """(words of `text` the engine need not read after loading `saved`, words in common).

    words: how many words `saved` is. The first number is 0 if the engine cannot
    go back from the end of `saved` to where the two part. With back 0 the text
    must start with all of `saved`.
    """
    if not saved or not words:
        return 0, 0
    common = words * len(os.path.commonprefix([saved, text])) // len(saved)
    return (common if words - common <= max(0, back - SPARE) else 0), common


class Keeper:
    def __init__(self, folder, stamp, enabled=lambda: True, memory=lambda: "working", clock=time.time,
                 back=lambda: BACK, talk=lambda: "chat", name=""):
        """stamp(): what the saved memory depends on (model file, engine), or None.
        back(), talk(): of the model, see catalog.py. name: the model, for the files."""
        state, note = names(name)
        self.state = os.path.join(folder, state)
        self.part = self.state + ".part"
        self.note_file = os.path.join(folder, note)
        self.stamp, self.enabled, self.memory, self.clock = stamp, enabled, memory, clock
        self.lock = threading.Lock()
        self.back, self.talk = back, talk
        self.candidate = None                   # (talk, beginning) of the last request with tools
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

    # ---- loading ----

    def in_file(self, text=None):
        """reusable() of the saved file for this text (None: its own), or None without a file to load."""
        if not self.enabled() or self.memory() == "danger" or not self.valid():
            return None
        saved, words = self.note["text"], self.note["words"]
        return reusable(saved, words, saved if text is None else text, self.back())

    def wanted_load(self, found, same=0):
        """The file to load, or None. found: in_file(); same: words the engine can reuse already."""
        return self.state if found and found[0] - same >= GAIN else None

    def loaded(self, ok):
        if not ok:              # broken: it is made again when the engine is idle
            _remove(self.state)

    # ---- saving ----

    def seen(self, beginning, talk="chat"):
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
        self.candidate = talk, beginning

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
        # never a text that another kind of model was given
        talk, text = self.candidate or (note and (note.get("talk", "chat"), note["text"])) or (None, None)
        if talk != self.talk():
            return None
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
                        "written": self.clock(), "talk": self.talk(), "text": text}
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
