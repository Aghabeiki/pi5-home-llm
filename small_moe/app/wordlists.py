"""The word lists in /data/wordlists: list them, build them."""
import hashlib
import json
import os
import re
import threading

import wordlist

NAME = re.compile(r"[a-z0-9_-]{1,40}")
ALL = "all"
SCRIPT = re.compile(r"[a-z-]{2,24}")
RULE = 1                # raise it when the way of counting changes


class Wordlists:
    def __init__(self, folder, gguf, on_built=lambda name, use: None, vocabulary=lambda: 0):
        """gguf(): path of a model file with the words, or None.
        vocabulary(): a number that changes when the words change."""
        self.folder, self.gguf, self.on_built, self.vocabulary = folder, gguf, on_built, vocabulary
        self.scripts_file = os.path.join(folder, "scripts.json")
        self.scanner, self.scan_failed = None, None
        self._scripts = None            # the content of the file
        os.makedirs(folder, exist_ok=True)
        self.extra_file = os.path.join(folder, "extra.words")
        self.lock = threading.Lock()
        self.thread = None
        self.building, self.error, self.total = False, "", None
        self.last = None        # the list built last: {"name", "words"}
        self._counts = {}

    def path(self, name):
        """Path of a list that exists, or None (also for "all")."""
        if name == ALL or not NAME.fullmatch(name or ""):
            return None
        path = os.path.join(self.folder, name + ".txt")
        return path if os.path.isfile(path) else None

    def _count(self, path):
        try:
            when = os.stat(path).st_mtime_ns
            if self._counts.get(path, (None,))[0] != when:
                with open(path, "rb") as f:
                    self._counts[path] = (when, len(f.read().split()))
            return self._counts[path][1]
        except OSError:
            return 0

    def extra(self):
        try:
            with open(self.extra_file, encoding="utf-8") as f:
                return f.read()
        except (OSError, UnicodeError):
            return ""

    # ---- the writing systems of the word table ----

    def scripts(self):
        """{"scripts": [...], "total": n} of the word table, or None while unknown.
        Read once per vocabulary, in the background."""
        gguf = self.gguf()
        if not gguf:
            return None
        key = [RULE, self.vocabulary()]
        if self._scripts is None:
            try:
                with open(self.scripts_file) as f:
                    self._scripts = json.load(f)
            except (OSError, ValueError):
                self._scripts = {}
        if isinstance(self._scripts, dict) and self._scripts.get("key") == key:
            return self._scripts
        with self.lock:
            if self.scan_failed != key and not (self.scanner and self.scanner.is_alive()):
                self.scanner = threading.Thread(target=self._scan, args=(gguf, key), daemon=True)
                self.scanner.start()
        return None

    def _scan(self, gguf, key):
        try:
            tokens = wordlist.read_vocab(gguf)[0]
            self._scripts = {"key": key, "total": len(tokens), "scripts": wordlist.table(wordlist.count(tokens))}
            with open(self.scripts_file + ".tmp", "w") as f:
                json.dump(self._scripts, f)
            os.replace(self.scripts_file + ".tmp", self.scripts_file)
        except (OSError, ValueError, MemoryError) as e:
            self.scan_failed = key
            print("word table: %s" % e, flush=True)

    def status(self):
        found = self.scripts()
        names = sorted(n[:-4] for n in os.listdir(self.folder)
                       if n.endswith(".txt") and NAME.fullmatch(n[:-4]) and n[:-4] != ALL)
        return {"lists": [{"name": n, "words": self._count(os.path.join(self.folder, n + ".txt"))}
                          for n in names],
                "building": self.building, "error": self.error, "last": self.last,
                "total": found["total"] if found else self.total,
                "scripts": found["scripts"] if found else [],
                "scanning": bool(self.scanner and self.scanner.is_alive()),
                "extra": self.extra()}

    def build(self, scripts, extra, use=False):
        """use: the list is put to use as soon as it is built."""
        if (not isinstance(scripts, list) or not 0 < len(scripts) <= 200
                or not all(isinstance(c, str) and SCRIPT.fullmatch(c) for c in scripts)):
            raise ValueError("Choose at least one writing system.")
        if not isinstance(extra, str) or len(extra) > 20000:
            raise ValueError("The extra words are too long.")
        words = [w.strip() for w in extra.splitlines() if w.strip()]
        if any(len(w) > 60 for w in words) or len(words) > 500:
            raise ValueError("At most 500 extra words of 60 letters, one per line.")
        gguf = self.gguf()
        if not gguf:
            raise ValueError("Download the model first.")
        with self.lock:
            if self.building:
                return False
            self.building, self.error, self.last = True, "", None
        scripts = sorted(set(scripts))
        name = "-".join(scripts)
        if len(name) > 30:          # a name has at most 40 letters
            name = "%d-scripts-%s" % (len(scripts), hashlib.sha256(name.encode()).hexdigest()[:8])
        name += "-extra" if words else ""
        try:
            with open(self.extra_file + ".tmp", "w", encoding="utf-8") as f:
                f.write("".join(w + "\n" for w in words))
            os.replace(self.extra_file + ".tmp", self.extra_file)
            self.thread = threading.Thread(target=self._build, args=(gguf, name, scripts, words, use), daemon=True)
            self.thread.start()
        except BaseException:       # a full card, a broken letter: not "building" for ever
            self.building = False
            raise
        return True

    def _build(self, gguf, name, scripts, words, use):
        try:
            kept, self.total = wordlist.build(gguf, os.path.join(self.folder, name + ".txt"), scripts, words)
            self.on_built(name, use)
            self.last = {"name": name, "words": kept}
        except (OSError, ValueError, MemoryError) as e:
            self.error = "The list could not be built: %s" % e
        finally:
            self.building = False
