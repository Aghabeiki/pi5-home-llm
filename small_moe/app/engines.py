"""The engine programs: our own `sme`, and Google's LiteRT-LM behind google_run.py.

Everything that differs between them and is not a number of a model (catalog.py)
is here: what each can do, which files it has and how it is started.
"""
import collections
import hashlib
import json
import os
import shutil

import catalog
import model

# the package litert-lm-api in the image (Dockerfile); google_run.py notes the one it prepared with
GOOGLE_VERSION = "0.21.0"
GOOGLE_RUN = ("python3", "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "google_run.py"))

# args: without the room for experts; room_flag: what goes before it, or None
Program = collections.namedtuple("Program", "model args room_flag")
# stamp: changes with the files; layers: [(offset, length)] in the first mapped file, or None if unknown
Look = collections.namedtuple("Look", "stamp layers")


def size(path):
    """Bytes of a file, or of all files in a folder."""
    if os.path.isdir(path):
        return sum(size(os.path.join(path, n)) for n in os.listdir(path))
    return os.path.getsize(path)


def remove(path):
    """A file or a folder, if it is there."""
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)


class Runtime:
    """One engine program. All methods are for one model name."""

    label = ""              # for the page; our own engine has none
    forms = False           # an answer can be held to a form (tool_choice, json_schema)
    knobs = False           # takes "try" with each request: cores, guesses; so it can be tested
    word_lists = False      # takes a list of the words it may write
    saves = False           # can write what it read to a file and load it (keeper.py)

    def __init__(self, folder):
        self.folder = folder        # of the models' files

    @classmethod
    def takes_words(cls, name):
        """Word lists are made of Gemma's words."""
        return cls.word_lists and catalog.MODELS[name]["talk"] == "chat"

    def source(self, name):
        """The downloaded file."""
        return os.path.join(self.folder, catalog.MODELS[name]["stored"])

    def prepared(self, name):
        """The file or folder made from it."""
        return os.path.join(self.folder, catalog.MODELS[name]["prepared"])

    def extra(self, name):
        """Other files the program makes; they are deleted with the model."""
        return ()

    def mapped(self, name):
        """The files whose pages are the model in memory."""
        return (self.prepared(name),)

    def in_ram(self, name, size):
        """How much of `size` bytes of the mapped files counts as the model."""
        return size

    def prepare(self, name):
        """The argument list of the program that prepares the model."""
        raise NotImplementedError

    def look(self, name):
        """A Look at the prepared model, or None if it cannot be used."""
        raise NotImplementedError

    def program(self, name, context, words):
        """The Program that answers. words: the file of the chosen word list, or None."""
        raise NotImplementedError

    def version(self):
        """A text that changes when the engine changes, or None if it is not there."""
        raise NotImplementedError

    def code(self):
        """The version as a number, for the debug log."""
        raise NotImplementedError


class Own(Runtime):
    forms = knobs = word_lists = saves = True

    def __init__(self, folder, sme):
        super().__init__(folder)
        self.sme = sme
        self._looks = {}                # model: the last Look, so that a file is read once
        self._hash = (None, "")         # of the program

    def extra(self, name):
        return (self.prepared(name) + ".use",)      # the engine's note of the experts used

    def prepare(self, name):
        helper = catalog.MODELS[name]["helper"]
        helper = os.path.join(self.folder, helper[1]) if helper else "-"
        return [self.sme, "convert", self.source(name), helper, self.prepared(name)]

    def look(self, name):
        out = self.prepared(name)
        try:
            st = os.stat(out)
            stamp = (st.st_mtime_ns, st.st_size, os.path.getsize(self.source(name)))
        except OSError:
            return None
        seen = self._looks.get(name)
        if not seen or seen.stamp != stamp:
            seen = self._looks[name] = Look(stamp, model.inspect(out, stamp[2]))
        return seen if seen.layers is not None else None

    def program(self, name, context, words):
        args = [self.sme, "run", self.prepared(name), "-t", "0", "-c", str(context)]
        if words and self.takes_words(name):
            args += ["-l", words]
        return Program(name, args, "-m")

    def version(self):
        try:
            st = os.stat(self.sme)
            seen = (st.st_mtime_ns, st.st_size)
            if self._hash[0] != seen:
                with open(self.sme, "rb") as f:
                    self._hash = (seen, hashlib.sha256(f.read()).hexdigest())
        except OSError:
            return None
        return self._hash[1]

    def code(self):
        return int(self.version()[:8], 16)


class Google(Runtime):
    """The prepared model is a folder: the library's cache of the file, and "ready.json",
    which google_run.py writes last."""

    label = "Google engine"

    def __init__(self, folder, command):
        super().__init__(folder)
        self.command = list(command)    # of google_run.py

    def mapped(self, name):
        cache = self.prepared(name)
        return (self.source(name),) + tuple(os.path.join(cache, n) for n in sorted(os.listdir(cache))
                                            if n.endswith(".xnnpack_cache"))

    def in_ram(self, name, size):
        return min(size, catalog.MODELS[name]["ram"])   # the files are bigger than what it needs

    def prepare(self, name):
        return self.command + ["prepare", self.source(name), self.prepared(name)]

    def look(self, name):
        """Only if the note is of this file and this package; else it is prepared again."""
        try:
            with open(os.path.join(self.prepared(name), "ready.json")) as f:
                note = json.load(f)
            st = os.stat(self.source(name))
        except (OSError, ValueError):
            return None
        if note != {"version": GOOGLE_VERSION, "size": st.st_size, "mtime_ns": st.st_mtime_ns}:
            return None
        return Look((st.st_mtime_ns, st.st_size), None)

    def program(self, name, context, words):
        return Program(name, self.command + ["run", self.source(name), self.prepared(name), "-c", str(context)],
                       None)

    def version(self):
        return GOOGLE_VERSION

    def code(self):
        return int("".join("%03d" % int(n) for n in GOOGLE_VERSION.split(".")))


KINDS = {"own": Own, "google": Google}      # the catalog's "engine"


def of(name):
    """The class of the model's engine, to ask what it can do."""
    return KINDS[catalog.MODELS[name]["engine"]]
