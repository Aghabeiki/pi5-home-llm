"""Fetch the files of a model from Hugging Face. Only starts when asked.

Each model (catalog.py) needs its own file and a helper file, which some
models share. They are all in one folder; each model has its own Downloader.
"""
import hashlib
import http.client
import json
import os
import shutil
import threading
import time
import urllib.error
import urllib.request

import catalog

HOST = "https://huggingface.co"
RETRIES = 3
CHUNK = 1 << 20


class Failed(Exception):
    """An error that trying again does not fix."""


class Stopped(Exception):
    pass


def _network(work):
    """work() only talks to the server: whatever goes wrong there is worth another try."""
    try:
        return work()
    except urllib.error.URLError:       # these say what they are
        raise
    except OSError as e:                # a lost route, a broken TLS record
        raise ConnectionError(e.strerror or str(e))


class Downloader:
    """Fetches the files one after the other. A file gets its final name only
    after its checksum was right. The first file is the model, the other its
    helper, which another model may use too."""

    def __init__(self, folder, host, files, pause=5, spare=catalog.spare(catalog.DEFAULT)):
        self.folder, self.host, self.pause, self.spare = folder, host, pause, spare
        os.makedirs(folder, exist_ok=True)
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.thread = None
        self.state, self.error, self.speed = "idle", "", 0.0
        self.sha_ok = None
        self.files = [{"repo": f[0], "name": f[1], "size": f[2], "remote": f[3] if len(f) > 3 else f[1],
                       "sha": None, "have": 0} for f in files]
        self.refresh()

    def _saved_meta(self):
        try:
            with open(self._meta()) as f:
                saved = json.load(f)
            return saved if isinstance(saved, dict) else {}
        except (OSError, ValueError):
            return {}

    def refresh(self):
        """Look at the files again: another model's download may have fetched
        the shared one. Nothing to do while this download runs."""
        if self.busy():
            return
        saved = self._saved_meta()
        for item in self.files:
            try:
                m = saved.get(item["name"])
                if m:
                    item["size"], item["sha"] = int(m["size"]), m["sha256"]
            except (ValueError, KeyError, TypeError):
                pass
            path = self.path(item["name"])
            item["have"] = item["size"] if self._length(path) == item["size"] else self._length(path + ".part")
        if self.complete():
            self.state, self.error, self.sha_ok = "done", "", True
        elif self.state in ("done", "idle", "stopped"):
            self.state, self.sha_ok = "stopped" if self.files[0]["have"] else "idle", None

    def _meta(self):
        return os.path.join(self.folder, "model.json")

    def path(self, name):
        return os.path.join(self.folder, name)

    def complete(self):
        return all(self._length(self.path(i["name"])) == i["size"] for i in self.files)

    @property
    def size(self):
        return sum(i["size"] for i in self.files)

    @property
    def done(self):
        return sum(i["have"] for i in self.files)

    @staticmethod
    def _length(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0

    def need(self):
        """Free bytes wanted before the rest is downloaded; 0 if nothing is missing."""
        return 0 if self.complete() else self.size - self.done + self.spare

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def status(self):
        self.refresh()
        size, done, eta = self.size, self.done, None
        if self.state == "downloading" and self.speed > 0:
            eta = int((size - done) / self.speed)
        return {"files": [{"name": i["name"], "size": i["size"], "have": i["have"]} for i in self.files],
                "size": size, "sha_ok": self.sha_ok,
                "download": {"state": self.state, "done": done, "speed": int(self.speed),
                             "eta_s": eta, "error": self.error}}

    def start(self):
        with self.lock:
            self.refresh()
            if self.busy() or self.state == "done":
                return False
            self.stop_flag.clear()
            self.state, self.error, self.speed, self.sha_ok = "checking", "", 0.0, None
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            return True

    def stop(self, wait=0):
        self.stop_flag.set()
        if wait and self.thread:
            self.thread.join(wait)

    def delete(self, keep=()):
        """Remove the files, but not the names in `keep`."""
        with self.lock:
            self.stop(wait=40)
            if self.busy():
                return False
            meta = self._saved_meta()
            for i in self.files:
                if i["name"] not in keep:
                    self._remove(self.path(i["name"]))
                    self._remove(self.path(i["name"]) + ".part")
                    meta.pop(i["name"], None)
                    i["have"], i["sha"] = 0, None
            if meta:
                self._write_meta(meta)
            else:
                self._remove(self._meta())
            self.state, self.error, self.sha_ok = "idle", "", None
            self.refresh()
            return True

    def _run(self):
        try:
            self._fetch()
        except Stopped:
            self.state = "stopped"
        except Failed as e:
            self.state, self.error = "error", str(e)
        except OSError as e:
            self.state, self.error = "error", "Could not write the file: %s" % (e.strerror or e)
        except Exception as e:  # never leave the page at "downloading"
            self.state, self.error = "error", "Download failed: %s" % e
        self.speed = 0.0

    def _retry(self, work, have=lambda: 0):
        """work(), tried again after a lost connection. have(): the bytes there are; the
        tries are counted anew when there are more than ever before."""
        attempt, most = 0, have()
        while True:
            try:
                return work()
            except urllib.error.HTTPError as e:
                if e.code < 500 and e.code != 429:
                    raise Failed("The server answered %d %s." % (e.code, e.reason))
                problem = "the server answered %d" % e.code
            except (urllib.error.URLError, http.client.HTTPException,
                    ConnectionError, TimeoutError, ValueError) as e:
                problem = str(getattr(e, "reason", e))
            attempt += 1
            if have() > most:
                attempt, most = 0, have()
            if attempt > RETRIES:
                raise Failed("No connection after %d tries (%s). Press “Go on” to continue."
                             % (attempt, problem))
            if self.stop_flag.wait(self.pause):
                raise Stopped

    def _find(self, item):
        url = "%s/api/models/%s/tree/main" % (self.host, item["repo"])
        def listing():
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)

        files = _network(listing)
        for f in files:
            if f.get("path") == item["remote"] and f.get("lfs"):
                return f["size"], f["lfs"]["oid"]
        raise Failed("The file %s was not found on the server." % item["remote"])

    def _fetch(self):
        for item in self.files:
            path = self.path(item["name"])
            if self._length(path) == item["size"]:
                item["have"] = item["size"]
                continue
            self.state = "checking"
            size, sha = self._retry(lambda: self._find(item))
            if item["sha"] and sha != item["sha"]:
                self._remove(path + ".part")       # the file changed on the server
            item["size"], item["sha"] = size, sha
            self._save_meta()
            part = path + ".part"
            have = self._length(part)
            if have > size:
                self._remove(part)
                have = 0
            item["have"] = have
            free = shutil.disk_usage(self.folder).free
            need = self.size - self.done + self.spare
            if free < need:
                raise Failed("Not enough space: %.1f GB needed, %.1f GB free." % (need / 1e9, free / 1e9))
            self._retry(lambda: self._receive(item, part), lambda: self._length(part))
            self._verify(item, part)
        self.state, self.sha_ok = "done", True

    def _save_meta(self):
        meta = self._saved_meta()
        meta.update({i["name"]: {"size": i["size"], "sha256": i["sha"]} for i in self.files if i["sha"]})
        self._write_meta(meta)

    def _write_meta(self, meta):
        with open(self._meta() + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(self._meta() + ".tmp", self._meta())

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass

    def _receive(self, item, part):
        have, size = self._length(part), item["size"]
        self.state, item["have"] = "downloading", have
        if have >= size:
            return
        url = "%s/%s/resolve/main/%s" % (self.host, item["repo"], item["remote"])
        headers = {"Range": "bytes=%d-" % have} if have else {}
        request = urllib.request.Request(url, headers=headers)
        with _network(lambda: urllib.request.urlopen(request, timeout=30)) as r:
            if have and r.status != 206:
                have = 0                      # server ignored Range: start again
            elif have and not r.headers.get("Content-Range", "").startswith("bytes %d-" % have):
                raise ValueError("wrong part sent")
            start, first = time.monotonic(), have
            with open(part, "r+b" if have else "wb") as f:
                f.seek(have)
                while have < size:
                    if self.stop_flag.is_set():
                        raise Stopped
                    data = _network(lambda: r.read(min(CHUNK, size - have)))
                    if not data:
                        raise ConnectionError("connection closed early")
                    f.write(data)
                    have += len(data)
                    item["have"] = have
                    self.speed = (have - first) / max(time.monotonic() - start, 1e-3)
                    if have % (64 * CHUNK) < len(data):
                        self._uncache(f)

    @staticmethod
    def _uncache(f):
        """Keep the download from filling RAM that other apps could use."""
        f.flush()
        os.fdatasync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    def _verify(self, item, part):
        self.state, item["have"], self.speed = "verifying", 0, 0.0
        h = hashlib.sha256()
        with open(part, "r+b") as f:
            while True:
                if self.stop_flag.is_set():
                    item["have"] = self._length(part)
                    raise Stopped
                data = f.read(CHUNK)
                if not data:
                    break
                h.update(data)
                item["have"] += len(data)
            self._uncache(f)
        if h.hexdigest() != item["sha"]:
            self._remove(part)
            item["have"], self.sha_ok = 0, False
            raise Failed("The downloaded file is damaged and was removed. Press Download to try again.")
        os.replace(part, self.path(item["name"]))
        item["have"] = item["size"]
