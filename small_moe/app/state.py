"""Everything the dashboard shows: Pi, memory, settings, history, tests, demo data."""
import collections
import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import threading
import time

import catalog
import coretest
import cost
import debuglog
import download
import engine
import keeper
import memory
import model
import request
import sdtest
import settings
import wordlists
from demo import Demo

VERSION = "0.8.1"
HISTORY_STEP, HISTORY_LEN = 30, 120
TICK = 2                        # seconds between two looks at memory
# a change of model is undone when the engine then cannot start this often in a row
STARTS = 3
SETTLED = 120           # seconds the engine has to live before the change counts as good
LOG_LEN = 50
GONE = 30               # seconds a delete waits for the engine to let go
def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="replace").strip("\0\n ")
    except OSError:
        return None


def number(path, scale=1.0, base=10):
    try:
        return int(read(path), base) / scale
    except (TypeError, ValueError):
        return None


def pi_info():
    model = read("/proc/device-tree/model")
    if not model:
        for line in (read("/proc/cpuinfo") or "").splitlines():
            if line.startswith("Model") and ":" in line:
                model = line.split(":", 1)[1].strip()
    mhz = number("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1000)
    info = {"model": model or "unknown", "cores": os.cpu_count(),
            "temp_c": number("/sys/class/thermal/thermal_zone0/temp", 1000),
            "mhz": None if mhz is None else round(mhz), "load": round(os.getloadavg()[0], 2)}
    throttled = number("/sys/devices/platform/soc/soc:firmware/get_throttled", 1, 16)
    if throttled is not None:
        info["throttled"] = int(throttled)
    return info


def meminfo():
    values = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        key, _, rest = line.partition(":")
        if rest:
            values[key] = int(rest.split()[0]) * 1024
    return values.get("MemTotal", 0), values.get("MemAvailable", 0)


def psi_some10():
    for line in (read("/proc/pressure/memory") or "").splitlines():
        if line.startswith("some"):
            return float(line.split("avg10=")[1].split()[0])
    return None


class Tests:
    """Runs pibench, then the card test, in the background."""

    def __init__(self, data_dir, model_path, pibench):
        """model_path(): the model file in use, or None."""
        self.data_dir, self.model_path, self.pibench = data_dir, model_path, pibench
        try:            # left by a card test that the app was stopped in
            os.remove(os.path.join(data_dir, sdtest.TEMP))
        except OSError:
            pass
        self.file = os.path.join(data_dir, "tests.json")
        saved = settings.load_json(self.file)
        self.results = saved if isinstance(saved, list) else []
        self.running, self.progress = False, ""
        self.lock = threading.Lock()

    def status(self):
        return {"running": self.running, "progress": self.progress, "results": list(self.results)}

    def start(self):
        with self.lock:
            if self.running:
                return False
            self.running, self.progress, self.results = True, "starting", []
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self):
        try:
            self._pibench()
            self.progress = "card reading"
            try:
                self.results.append(sdtest.measure(self.data_dir, self.model_path()))
            except (OSError, RuntimeError) as e:
                self.results.append({"test": "sd_read", "error": str(e)})
            for item in self.results:
                report("test", item)
            report("pi", pi_info())
            with open(self.file, "w") as f:
                json.dump(self.results, f)
        finally:
            self.running, self.progress = False, ""

    def _pibench(self):
        if meminfo()[1] < 500 * 10 ** 6:
            self.results.append({"error": "Less than 500 MB of memory is free. Speed tests skipped."})
            return
        self.progress = "processor and memory"
        try:
            p = subprocess.Popen([self.pibench], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            self.results.append({"error": "Speed test program could not start: %s" % e.strerror})
            return
        timer = threading.Timer(180, p.kill)
        timer.start()
        try:
            for line in p.stdout:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    self.results.append(item)
                    self.progress = str(item.get("test", ""))
            code = p.wait()
        finally:
            timer.cancel()
            p.stdout.close()
        if code and not any("error" in r for r in self.results):
            self.results.append({"error": "Speed test program stopped early (code %d)." % code})


def report(kind, numbers):
    """One line of numbers for the app's log page. Never any text of a chat."""
    print("%s %s" % (kind, json.dumps(numbers)), flush=True)


def engine_times(done):
    """"cap", "read_cap" and "parts" of a done line, for the log page: numbers only, left out if missing."""
    def is_number(v):
        return type(v) in (int, float)

    out = {}
    for key in ("cap", "read_cap"):
        if is_number(done.get(key)):
            out[key] = done[key]
    parts = done.get("parts")
    if isinstance(parts, dict):
        clean = {side: {k: v for k, v in times.items() if re.fullmatch("[a-z_]{1,16}", k) and is_number(v)}
                 for side, times in parts.items() if side in ("read", "write") and isinstance(times, dict)}
        if clean:
            out["parts"] = clean
    return out


def rss_anon(pid):
    for line in (read("/proc/%d/status" % pid) or "").splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) * 1024
    return 0


class Converter:
    """Runs `sme convert` once, after the download. One per model."""

    def __init__(self, sme, folder, name=catalog.DEFAULT):
        self.sme, self.folder, self.name = sme, folder, name
        self.lock = threading.Lock()
        self.running, self.error = False, ""

    @property
    def source(self):
        return os.path.join(self.folder, catalog.MODELS[self.name]["stored"])

    @property
    def out(self):
        return os.path.join(self.folder, catalog.MODELS[self.name]["prepared"])

    def start(self):
        with self.lock:
            if self.running:
                return False
            self.running, self.error = True, ""
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self):
        tail = collections.deque(maxlen=3)
        try:
            for name in (self.out, self.out + ".part"):
                if os.path.exists(name):
                    os.remove(name)
            need = catalog.MODELS[self.name]["prepared_size"] + 10 ** 8
            if shutil.disk_usage(self.folder).free < need:
                self.error = "Not enough free space to prepare the model: %.1f GB needed." % (need / 1e9)
                return
            helper = catalog.MODELS[self.name]["helper"]
            helper = os.path.join(self.folder, helper[1]) if helper else "-"
            p = subprocess.Popen([self.sme, "convert", self.source, helper, self.out],
                                 stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                 errors="replace")
            for line in p.stderr:
                tail.append(line.strip())
                print(line, end="", flush=True)
            code = p.wait()
            p.stderr.close()
            if not code and model.inspect(self.out, os.path.getsize(self.source)) is None:
                self.error = "The prepared file does not fit this version of the app."
            elif code or not os.path.isfile(self.out):
                self.error = "Preparing the model failed (code %d). %s" % (code, " ".join(tail))
                if os.path.exists(self.out + ".part"):
                    os.remove(self.out + ".part")
        except OSError as e:
            self.error = "Preparing the model failed: %s" % (e.strerror or e)
        finally:
            self.running = False


class UnknownModel(ValueError):
    """A request named a model that is not ready here."""


class App:
    def __init__(self, data_dir, demo=False, pibench="/usr/local/bin/pibench",
                 sme="/usr/local/bin/sme", files=None, pauses=engine.PAUSES, host=download.HOST):
        """files: {model: files to download} in place of the catalog's, for tests."""
        os.makedirs(data_dir, exist_ok=True)
        self.settings = settings.Settings(data_dir)
        self.settings.take_over()
        folder = os.path.join(data_dir, "model")
        self.folder = folder
        self.downloaders = {}
        for name in catalog.MODELS:
            self.downloaders[name] = download.Downloader(
                folder, host=host, files=(files or {}).get(name) or catalog.files(name),
                spare=catalog.spare(name))
        self.converters = {name: Converter(sme, folder, name) for name in catalog.MODELS}
        # The model in use. The file also has the one before it, while a change is on trial.
        self.used_file = os.path.join(data_dir, "used-model.json")
        used = settings.load_json(self.used_file)
        self._used = used = used if isinstance(used, dict) else {}
        known = lambda v: v if v in catalog.MODELS else None
        self._model, self._last = None, known(used.get("model"))
        self._previous, self._trial = known(used.get("previous")), used.get("trial") is True
        self._by, self._why, self._at = "start", "", 0      # who asked for it, and when
        self.model_problem = used.get("problem") if isinstance(used.get("problem"), str) else ""
        self.model_lock = threading.RLock()
        self._lent = None               # runs for one waiting request, without being "in use"
        self._going = None              # is being deleted
        self._awaited = None            # the start model: another one answers while it is prepared
        self._layers = {}               # model: (file stamp, layers)
        self.tests = Tests(data_dir, self.source_in_use, pibench)
        self.wordlists = wordlists.Wordlists(os.path.join(data_dir, "wordlists"), self.gguf,
                                             self._list_built, self.vocabulary)
        self.sme = sme
        self._engine_hash = (None, "")
        self.memory_state = "working"
        keeper.take_over(data_dir, catalog.MODELS)
        self.keepers = {name: self._keeper(data_dir, name) for name in catalog.MODELS}
        self.room = memory.ExpertRoom()         # the memory for experts
        self.debug = debuglog.Debug(data_dir, lambda: self.settings.get()["debug_log"], self.debug_start)
        self.system = debuglog.System()
        self.engine = engine.Engine(self.command, self._log, self._may_start, pauses=pauses,
                                    keeper=lambda: self.keeper, knobs=self.knobs, debug=self.debug,
                                    sampler=self.sampler, room=self.expert_room,
                                    on_experts=self.room.said, choose=self.choose)
        self.coretest = coretest.CoreTest(self.engine, report, self._test_talk)
        self.demo = Demo(HISTORY_STEP) if demo else None
        self.history = collections.deque(maxlen=HISTORY_LEN)
        self.log_file = os.path.join(data_dir, "requests.json")
        entries, self.total = cost.load(settings.load_json(self.log_file), time.time())
        self.log = collections.deque(entries, maxlen=LOG_LEN)
        self.log_lock = threading.Lock()
        self._resident = (0.0, None, 0, None)
        self._list_stamp = None
        self._preloaded = None          # the engine's start time for which the model was asked for
        self.lock = threading.Lock()

    def _keeper(self, data_dir, name):
        """A model has its own saved beginning: it is still there after a switch and back."""
        spec = catalog.MODELS[name]
        return keeper.Keeper(data_dir, lambda: self._stamp(name),
                             lambda: self.settings.get()["keep_tool_list"], lambda: self.memory_state,
                             back=lambda: spec["back"], talk=lambda: spec["talk"], name=name)

    # ---- the models ----
    #
    # The START MODEL is the setting "model": it is used after a start of the app.
    # The model IN USE is one that is ready. Only the page, a request that names
    # another one, or losing it (deleted, does not start) changes it.

    def start_model(self):
        return self.settings.get()["model"]

    def ready(self, name):
        return name != self._going and self.layers(name) is not None

    def ready_models(self):
        return [n for n in catalog.MODELS if self.ready(n)]

    def in_use(self):
        """The model that answers, or None while no model is ready."""
        with self.model_lock:
            if self._awaited and self._awaited == self.start_model() and self.ready(self._awaited):
                self._take(self._awaited, "start")
            lost = self._model
            if lost and self.ready(lost):
                return lost
            ready = self.ready_models()
            if not ready:
                if lost and lost == self._going:
                    self._model = None
                return None
            start = self.start_model()
            fresh = not self._at        # the first one since the app started
            if start in ready:
                name, by = start, "start" if fresh or not lost else "fallback"
            elif fresh and self._last in ready:
                name, by = self._last, self._used.get("by")
            else:
                name, by = ready[0], "fallback"
            why = "deleted" if lost and lost == self._going else "only"
            if by not in ("start", "page", "program", "fallback"):
                by = "start"
            elif by == "fallback" and name == self._last and fresh:
                why = self._used.get("why", why)
            self._take(name, by, why if by == "fallback" else "")
            stands_in = by == "fallback" and why == "only" or fresh and name != start
            if stands_in and start != self._going and self.downloaders[start].complete():
                self._awaited = start
            if fresh and name == self._used.get("model") and by == self._used.get("by") != "start":
                self._at = self._used.get("at") or self._at     # asked for before the restart
                self._save_used()
            return name

    def _take(self, name, by, why=""):
        """Make `name` the model in use. self.model_lock is held."""
        old = self._model or self._last
        self._model, self._last, self._awaited = name, name, None
        self._by, self._why, self._at = by, why, int(time.time())
        if old != name:             # the engine starts again by itself (other file)
            if old:
                self.coretest.result = None             # measured with the other model
                self._resident = (0.0, None, 0, None)
                self.engine.forgive()
            self._previous = old if old and self.ready(old) else None
            self._trial = why != "failed"
        self._save_used()

    def active(self):
        """The model in use; while none is ready, the one that will be first."""
        name = self.in_use()
        if name:
            return name
        start = self.start_model()
        order = [start] + ([self._last] if self._last else []) + list(catalog.MODELS)
        return next((n for n in order if self.downloaders[n].complete()), start)

    def choose(self, job):
        """Called by the engine before a request's turn (None: nothing to do).
        False: the request's model is gone."""
        with self.model_lock:
            self._lent = None
            if job is None or job.model is None or job.model == self.in_use():
                return True
            if not self.ready(job.model):
                return False
            if job.named:
                self._take(job.model, "program")
            else:       # it named none: it must not undo the choice made while it waited
                self._lent = job.model
            return True

    def model_for(self, asked):
        """(model, named) for the field "model" of a request."""
        if asked is None or asked == "":
            return self.active(), False
        ready = self.ready_models()
        if isinstance(asked, str) and asked in ready:
            return asked, True
        name = str(asked)[:100]
        if name not in catalog.MODELS:
            what = "does not exist"
        elif self.downloaders[name].complete():
            what = "is not ready yet"
        else:
            what = "is not on the card"
        there = "Ready: %s." % ", ".join(ready) if ready else "No model is ready."
        raise UnknownModel('The model "%s" %s. %s' % (name, what, there))

    def context_of(self, name):
        """The longest chat: the setting, but not more than the model takes."""
        return min(self.settings.get()["context"], catalog.MODELS[name]["context"])

    @property
    def keeper(self):
        """The saved beginning of the model that runs."""
        return self.keepers[self.running_model()]

    @property
    def converter(self):
        """The converter of the model in use."""
        return self.converters[self.active()]

    def running_model(self):
        """The model of the engine program that runs now."""
        args = self.engine.args
        if args and self.engine.pid():
            for name in catalog.MODELS:
                if args[2] == self.converters[name].out:
                    return name
        return self.active()

    def _test_talk(self):
        name = self.active()
        talk = catalog.MODELS[name]["talk"]
        return request.TALK[talk], {"talk": talk, "model": name}

    def source_in_use(self):
        name = self.active()
        return self.converters[name].source if self.downloaders[name].complete() else None

    def gguf(self):
        """A GGUF with the words of the Gemma models (all have the same), or None.
        Word lists are made for them only."""
        gemma = [n for n, m in catalog.MODELS.items() if m["talk"] == "chat"]
        for name in gemma:
            if catalog.MODELS[name]["stored"].endswith(".gguf") and self.downloaders[name].complete():
                return self.converters[name].source
        if any(self.downloaders[n].complete() for n in gemma):
            return self._any_helper()
        return None

    def _any_helper(self):
        """The first helper file on the card (all have the same words), or None."""
        for m in catalog.MODELS.values():
            path = os.path.join(self.folder, m["helper"][1]) if m["helper"] else ""
            if os.path.isfile(path):
                return path
        return None

    def vocabulary(self):
        """A number that stays while the words stay the same: a helper's size."""
        helper = self._any_helper()
        return os.path.getsize(helper) if helper else 0

    def layers(self, name=None):
        """(offset, length) per layer of a converted file (without name: of the
        model in use), or None if it is not usable."""
        name = name or self.active()
        downloader, converter = self.downloaders[name], self.converters[name]
        if converter.running or not downloader.complete():
            return None
        try:
            st = os.stat(converter.out)
            stamp = (st.st_mtime_ns, st.st_size, os.path.getsize(converter.source))
        except OSError:
            return None
        info = self._layers.get(name)
        if not info or info[0] != stamp:
            info = self._layers[name] = (stamp, model.inspect(converter.out, stamp[2]))
        return info[1]

    # ---- what the page's buttons do, each for one model ----

    @staticmethod
    def _known(name):
        if not isinstance(name, str) or name not in catalog.MODELS:
            raise ValueError("Unknown model.")

    def start_download(self, name):
        """One download at a time: some share a helper file."""
        self._known(name)
        if any(d.busy() for n, d in self.downloaders.items() if n != name):
            raise ValueError("Another download is running. Wait, or stop it first.")
        downloader = self.downloaders[name]
        downloader.refresh()
        short = downloader.need() - shutil.disk_usage(self.folder).free
        if not downloader.complete() and short > 0:
            raise ValueError("Not enough space on the card: %.1f GB is missing." % (short / 1e9))
        started = downloader.start()
        if started:
            self.converters[name].error = ""
        return started

    def stop_download(self, name):
        self._known(name)
        self.downloaders[name].stop()

    def prepare_again(self, name):
        self._known(name)
        return self.downloaders[name].complete() and self.converters[name].start()

    def use_model(self, name):
        """The page's "Use": in use at once, and from now on the start model."""
        self._known(name)
        if not self.ready(name):
            raise ValueError("This model is not ready yet.")
        self.coretest.stop("Stopped, because another model was chosen.")
        self.settings.set({"model": name})
        with self.model_lock:
            self.model_problem = ""
            self._lent = None
            self._take(name, "page")
        self.engine.touch()

    @staticmethod
    def _bytes_of(paths):
        """Bytes of these files and of their unfinished ".part" files."""
        total = 0
        for path in paths:
            for path in (path, path + ".part"):
                try:
                    total += os.path.getsize(path)
                except OSError:
                    pass
        return total

    def _own_bytes(self, name):
        """Bytes of the files only this model has: not its helper."""
        converter = self.converters[name]     # ".use": the engine's note of the experts used
        return self._bytes_of((converter.source, converter.out, converter.out + ".use"))

    def helpers_in_use(self, but):
        """Helper files that a model other than `but` needs: one that is on the
        card or being downloaded."""
        return {m["helper"][1] for name, m in catalog.MODELS.items()
                if m["helper"] and name != but and (self._own_bytes(name) or self.downloaders[name].busy())}

    def model_bytes_on_card(self, name):
        """What deleting the model would free; the helper only if no other
        model needs it."""
        total = self._own_bytes(name)
        helper = catalog.MODELS[name]["helper"]
        if total and helper and helper[1] not in self.helpers_in_use(name):
            total += self._bytes_of((os.path.join(self.folder, helper[1]),))
        return total

    def remove_model(self, name):
        self._known(name)
        converter = self.converters[name]
        if converter.running:
            raise ValueError("This model is being prepared. Try again when it is done.")
        with self.model_lock:
            if self._going:
                raise ValueError("Another model is being deleted. Try again in a moment.")
            self._going = name      # from here on it is not ready: another one takes over
            before = self._model, self._by, self._why
        gone = False
        try:
            self._stop_engine_of(name)
            if not self.downloaders[name].delete(keep=self.helpers_in_use(name)):
                return False
            for path in (converter.out, converter.out + ".part", converter.out + ".use",
                         converter.out + ".use.part"):
                if os.path.exists(path):
                    os.remove(path)
            self.keepers[name].delete()
            converter.error = ""
            self._layers.pop(name, None)
            with self.model_lock:
                if self._previous == name:
                    self._previous = None
                if self._last == name:
                    self._last = None
                self._save_used()
            gone = True
        finally:
            self._going = None
            if not gone:
                self._keep_using(name, *before)

    def _keep_using(self, name, before, by, why):
        """A refused delete changes nothing: take the model back if only that replaced it."""
        with self.model_lock:
            if before == name and self._model != name and self._why == "deleted" and self.ready(name):
                self._take(name, by, why)

    def _stop_engine_of(self, name):
        """Wait until the engine program has let go of the model's file."""
        self.in_use()
        path, end = self.converters[name].out, time.monotonic() + GONE
        while self.engine.drop(path, "The model was deleted."):
            if time.monotonic() > end:
                raise ValueError("The engine is still busy with this model. Try again in a moment.")
            time.sleep(0.05)

    def models_status(self):
        s, available, pid = self.settings.get(), meminfo()[1], self.engine.pid()
        space = available + rss_anon(pid) if available and pid else available   # without the app itself
        in_use, start = self.in_use(), s["model"]
        out = {"start": start, "in_use": in_use, "by": self._by, "why": self._why, "at": self._at,
               "default": catalog.DEFAULT, "free": shutil.disk_usage(self.folder).free,
               "problem": self.model_problem, "all": {}}
        ready = self.ready_models()
        for name, m in catalog.MODELS.items():
            downloader, converter = self.downloaders[name], self.converters[name]
            now = downloader.status()["download"]
            context = self.context_of(name)
            others = [n for n in ready if n != name]
            out["all"][name] = {
                "name": m["name"], "download": downloader.size, "card": downloader.size + m["prepared_size"],
                "ram": m["ram"], "context": context, "contexts": catalog.contexts(name), "note": m["note"],
                "link": m["link"], "licence": m["licence"], "thinks": s["think"][name],
                "warnings": memory.memory_warnings(name, context, space, s["reserve_mb"] * 10 ** 6,
                                            s["expert_mb"]),
                "experts": bool(m["experts"]),
                "ready": name in ready, "downloaded": downloader.complete(),
                "missing": 0 if downloader.complete() else downloader.size - downloader.done,
                "short": max(0, downloader.need() - out["free"]),
                "on_card": self.model_bytes_on_card(name), "preparing": converter.running,
                "downloading": downloader.busy(), "state": now["state"], "have": now["done"],
                "speed": now["speed"], "eta_s": now["eta_s"],
                "problem": converter.error or now["error"], "prepare_failed": bool(converter.error),
                # who answers if this one is deleted while it is in use
                "next": start if start in others else (others[0] if others else None)}
        return out

    # ---- a change of model ----

    def _save_used(self):
        try:
            with open(self.used_file + ".tmp", "w") as f:
                json.dump({"model": self._last, "previous": self._previous, "trial": self._trial,
                           "by": self._by, "why": self._why, "at": self._at,
                           "problem": self.model_problem}, f)
            os.replace(self.used_file + ".tmp", self.used_file)
        except OSError as e:
            print("model: %s" % e, flush=True)

    def _watch_change(self):
        """While a change is new: undo it if the engine cannot start with the model."""
        with self.model_lock:
            name = self.in_use()
            if not name or not self._trial:
                return
            if self.engine.fails >= STARTS and self.running_model() == name:
                self._go_back(name)
            elif self.engine.pid() and not self.engine.fails and time.monotonic() - self.engine.started > SETTLED:
                self._trial = False
                self._save_used()

    def _go_back(self, failed):
        """To the one before, else the start model, else any ready one."""
        with self.model_lock:
            start = self.start_model()
            order = [self._previous, start] + list(catalog.MODELS)
            other = next((n for n in order if n and n != failed and self.ready(n)), None)
            self._trial = False
            if not other:
                self._save_used()
                return
            names = catalog.MODELS[failed]["name"], catalog.MODELS[other]["name"]
            said = self.engine.error.split(". ")[0]
            self.model_problem = ("“%s” did not start %d times in a row, so the app went back to "
                                  "“%s”. %sThe log page has the engine’s own message."
                                  % (names[0], STARTS, names[1], said + ". " if said else ""))
            print(self.model_problem, flush=True)
            self._take(other, "fallback", "failed")     # first: a full card refuses the setting
            if start == failed:     # else it would be tried again after every start of the app
                self.settings.set({"model": other})

    # ---- model and engine ----

    def knobs(self):
        s = self.settings.get()
        return {"cap": s["write_cores"], "read_cap": s["read_cores"], "guess": -1,
                "debug": int(self.debug.on())}

    def sampler(self, pid):
        return debuglog.Sampler(pid, self.system, self._model_bytes, lambda: self._resident[2])

    def _model_bytes(self):
        """Bytes of the converted file that are in RAM now, or None."""
        try:
            pages = memory.Pages(self.converters[self.running_model()].out)
            try:
                return pages.resident()
            finally:
                pages.close()
        except (OSError, ValueError):
            return None

    def debug_start(self):
        """The first line of the debug log: what the numbers were measured on."""
        def code(path, names):
            text = read(path) or ""
            chosen = re.search(r"\[(\w+)\]", text)
            word = chosen.group(1) if chosen else text
            return names.index(word) + 1 if word in names else 0

        def version(text):
            return [int(x) for x in re.findall(r"\d+", text)[:3]]

        s = self.settings.get()
        stamp = self._stamp(self.running_model())
        out = {"app": version(VERSION), "model": self.running_model(), "kernel": version(platform.release()),
               "page": os.sysconf("SC_PAGE_SIZE"), "cores": os.cpu_count(),
               # 1 performance, 2 ondemand, 3 powersave, 4 schedutil, 5 conservative
               "governor": code("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor",
                                ["performance", "ondemand", "powersave", "schedutil", "conservative"]),
               "huge_pages": code("/sys/kernel/mm/transparent_hugepage/enabled", ["always", "madvise", "never"]),
               "ram_mb": meminfo()[0] // 10 ** 6,
               "settings": dict({k: v for k, v in s.items() if type(v) in (int, bool)}, think=s["think"]),
               "own_word_list": s["word_list"] != wordlists.ALL}
        if stamp:       # model file size, and the engine program as a number
            out["model_mb"], out["engine"] = stamp[0] // 10 ** 6, int(stamp[2][:8], 16)
        return out

    def start_cores(self):
        if self.tests.status()["running"]:
            raise ValueError("“Test my Pi” is running. Try again when it is done.")
        if self.memory_state == "danger":
            raise ValueError("Too little memory is free. Try again later.")
        return self.coretest.start()

    def start_pi_test(self):
        if self.coretest.running:
            raise ValueError("The core test is running. Try again when it is done.")
        return self.tests.start()

    def use_cores(self):
        """The dashboard's "Use these": take what the last test found."""
        result = self.coretest.result
        if not result:
            raise ValueError("Run the test first.")
        self.settings.set({"read_cores": result["use"]["read"], "write_cores": result["use"]["write"]})

    def _stamp(self, name):
        """What a saved tool list depends on: the model, its file and the engine."""
        try:
            model_file, program = os.stat(self.converters[name].out), os.stat(self.sme)
            seen = (program.st_mtime_ns, program.st_size)
            if self._engine_hash[0] != seen:
                with open(self.sme, "rb") as f:
                    self._engine_hash = (seen, hashlib.sha256(f.read()).hexdigest())
        except OSError:
            return None
        return [model_file.st_size, model_file.st_mtime_ns, self._engine_hash[1], name]

    def command(self):
        lent = self._lent
        name = lent if lent and self.ready(lent) else self.active()
        if self.demo or not self.ready(name):
            return None
        s = self.settings.get()
        args = [self.sme, "run", self.converters[name].out, "-t", "0", "-c", str(self.context_of(name))]
        words = self.wordlists.path(s["word_list"])
        if words and catalog.MODELS[name]["talk"] == "chat":    # a list of Gemma's words
            args += ["-l", words]
        return args

    def _may_start(self):
        return self.memory_state != "danger"

    def _list_built(self, name, use):
        # the list in use, built again, is seen by tick(): its file has a new time
        if use and self.settings.get()["word_list"] != name:
            self.settings.set({"word_list": name})      # other arguments: the engine starts again

    # ---- requests ----

    def ask(self, body, source):
        """Check a request and hand it to the engine."""
        name, named = self.model_for(body.get("model"))     # first: nothing is queued for a wrong name
        settings_now, most = self.settings.get(), self.context_of(name)
        asked, head, think = request.check(body, name, settings_now, most)
        if self.memory_state == "danger":
            raise engine.Unavailable("Too little memory is free. Try again later.")
        self.coretest.stop()
        asked.job = self.engine.submit(asked.fields, source, head, model=name, named=named, think=think,
                                       talk=catalog.MODELS[name]["talk"])
        return asked

    def _log(self, job, done):
        if job.source == "test":
            return
        def num(key):
            v = done.get(key)
            return v if type(v) in (int, float) and v >= 0 else 0
        entry = {"t": int(time.time()), "from": job.source, "model": job.model or self.running_model(),
                 "read": max(0, num("prompt_n") - num("cached_n")), "cached": num("cached_n"),
                 "written": num("n"), "thought": num("think_n"),
                 "think": job.think,      # on or off, and whether the request or the setting said so
                 "read_s": num("read_s"), "write_s": num("write_s"),
                 "draft_n": num("draft_n"), "draft_ok": num("draft_ok")}
        said = done.get("experts")
        experts = {k: said[k] for k in ("ram", "loads", "mb", "wait_s")
                   if type(said.get(k)) in (int, float) and said[k] >= 0} if isinstance(said, dict) else {}
        if "mb" in experts:
            entry["card_mb"] = experts["mb"]        # read from the card for this answer
        if experts:
            self.debug.line("experts", job.fields["id"], experts)
        m = self.memory_now()
        price = self.answer_cost(cost.seconds_of(entry))
        report("answer", dict(entry, temp_c=pi_info()["temp_c"],
                              room_mb=m["room"] // 10 ** 6, model_mb=m["model_resident"] // 10 ** 6,
                              **({} if price is None else {"cost": price}),
                              **({"start": job.start} if job.start else {}), **engine_times(done),
                              **({"experts": experts} if experts else {})))
        with self.log_lock:
            self.log.append(entry)
            self.total = cost.add(self.total, entry)
            self._save_log()
        with self.model_lock:
            name = catalog.MODELS.get(entry["model"], {}).get("name")
            works = self.model_problem.startswith("“%s”" % name)        # it did start after all
            if works:
                self.model_problem = ""
            if self._trial and entry["model"] == self._model:
                self._trial = False             # it answered: the change is good
                works = True
            if works:
                self._save_used()

    def _save_log(self):
        """The answers and the totals, in one write. Numbers only, never the text."""
        try:
            with open(self.log_file + ".tmp", "w") as f:
                json.dump({"log": list(self.log), "total": self.total}, f)
            os.replace(self.log_file + ".tmp", self.log_file)
        except OSError as e:
            print("request log: %s" % e, flush=True)

    # ---- cost ----

    def answer_cost(self, seconds):
        """What `seconds` of work cost, or None without a price."""
        s = self.settings.get()
        return cost.money(s, seconds)["both"] if cost.filled(s) else None

    def word_prices(self, name):
        """Price of one word read and written, as plain decimal texts; None without a
        price, or before this model's speed was measured."""
        s = self.settings.get()
        if not cost.filled(s):
            return None
        with self.log_lock:
            rates = cost.speeds(cost.of_model(self.log, name))
        if not all(rates):
            return None
        return tuple(cost.plain(cost.word_price(s, rate)) for rate in rates)

    def model_time(self, name):
        """When the model was prepared, in seconds since 1970."""
        try:
            return int(os.path.getmtime(self.converters[name].out))
        except OSError:
            return 0

    def reset_cost(self):
        with self.log_lock:
            self.total = cost.new_total(time.time())
            self._save_log()

    def wake(self):
        if self.memory_state in ("working", "quiet") and not self.demo:
            self.engine.touch()
            self.engine.send("wake")
        return True

    # ---- memory ----

    def resident(self):
        """(bytes of the converted file in RAM, share per layer), looked at most every 10 s."""
        name = self.running_model()
        layers = self.layers(name)
        now_stamp = self._layers[name][0] if layers else None
        with self.lock:
            when, stamp, total, shares = self._resident
            if stamp == (name, now_stamp) and (shares is None) == (layers is None) and time.monotonic() - when < 10:
                return total, shares
            total, shares = 0, None
            if layers:
                try:
                    pages = memory.Pages(self.converters[name].out)
                    try:
                        total = pages.resident()
                        shares = [round(min(1.0, pages.resident(off, n) / n), 2) for off, n in layers]
                    finally:
                        pages.close()
                except OSError:
                    pass
            self._resident = (time.monotonic(), (name, now_stamp), total, shares)
            return total, shares

    def memory_now(self):
        total, available = meminfo()
        resident = min(self.resident()[0], available)
        psi = psi_some10()
        reserve = self.settings.get()["reserve_mb"] * 10 ** 6
        pid = self.engine.pid()
        own = rss_anon(pid) if pid else 0
        # Experts are the engine's own memory, but it can give them back: count them as room.
        spec = catalog.MODELS[self.running_model()]["experts"] if pid else None
        experts = min(self.room.ram * spec["bytes"], own) if spec else 0
        return {"total": total, "available": available, "model_resident": resident, "experts": experts,
                "engine_own": own - experts, "room": available - resident + experts, "reserve": reserve,
                "psi_some10": psi, "state": self.memory_state}

    # ---- memory for experts ----

    def _free_for_experts(self, name):
        """Bytes left for experts, with what the engine holds now."""
        s = self.settings.get()
        pid = self.engine.pid()
        try:
            size = os.path.getsize(self.converters[name].out)
        except OSError:
            size = catalog.MODELS[name]["ram"]
        return memory.experts_free(name, meminfo()[1] + (rss_anon(pid) if pid else 0), size,
                                   s["reserve_mb"] * 10 ** 6, self.context_of(name))

    def _experts_room(self, name, limit=0):
        """MB for the experts that fit now, or `limit` MB if that is set."""
        return memory.experts_room(self._free_for_experts(name), limit, *memory.expert_limits(name))

    def expert_room(self, args):
        """MB for the experts of the engine started with args, or None without experts."""
        name = next((n for n in catalog.MODELS if args[2] == self.converters[n].out), None)
        if not name or not catalog.MODELS[name]["experts"]:
            return None
        s = self.settings.get()
        key = (name, s["context"], s["expert_mb"], s["reserve_mb"])
        mb = self.room.amount(key, self._experts_room(name, s["expert_mb"]))
        if not self.engine.pid() or self.engine.quiet:     # it holds nothing: other apps may have grown
            mb = self.room.at_most(self._experts_room(name))
        return mb

    def _watch_experts(self):
        args = self.engine.args
        if not self.engine.pid() or not args or self.expert_room(args) is None:
            return
        name = self.running_model()
        available = meminfo()[1]
        if not available:
            return
        s, before = self.settings.get(), self.room.mb
        mb = self.room.tick(time.monotonic(), available - min(self.resident()[0], available),
                            s["reserve_mb"] * 10 ** 6, self._experts_room(name, s["expert_mb"]),
                            memory.expert_limits(name)[0], grow=not self.engine.quiet,
                            fits=self._experts_room(name))
        if mb < before:
            self.room.cut(catalog.MODELS[name]["experts"]["bytes"])
        self.engine.update_room()

    def tick(self):
        """One look at the model files and at memory."""
        if not any(c.running for c in self.converters.values()):
            for name in [self.start_model(), self.active()] + list(catalog.MODELS):
                if (name != self._going and self.downloaders[name].complete()
                        and not self.converters[name].error and self.layers(name) is None):
                    self.converters[name].start()
                    break
        self._watch_change()
        if not self.settings.get()["keep_tool_list"]:
            for kept in self.keepers.values():
                kept.due()              # deletes what it has
        s = self.settings.get()
        path = self.wordlists.path(s["word_list"])
        stamp = (path, os.stat(path).st_mtime_ns) if path else None
        if (self._list_stamp and stamp and stamp[0] == self._list_stamp[0] and stamp != self._list_stamp
                and "-l" in (self.engine.args or ())):     # Ling has no use for a list
            self.engine.restart()       # the list was changed on disk
        self._list_stamp = stamp
        self._watch_experts()           # first: experts are given back before anything else
        m = self.memory_now()
        before = self.memory_state
        status = self.engine.status()["state"]
        policy = memory.Policy(s["idle_minutes"], s["reserve_mb"] * 10 ** 6)
        busy = status == "busy" or self.engine.waiting > 0
        self.memory_state, give = policy.tick(m["room"], m["psi_some10"] or 0, self.engine.idle_seconds(),
                                              busy, status == "quiet")
        if self.debug.on() and self.memory_state != before:
            states = ["working", "quiet", "pressure", "danger"]        # 0 to 3 in the log
            self.debug.line("memory_state", None, {"state": states.index(self.memory_state),
                                                   "room_mb": m["room"] // 10 ** 6,
                                                   "psi": m["psi_some10"]})
        if give and status == "ready":
            self.engine.send("quiet")
            self._resident = (0.0, None, 0, None)
        elif (self._preloaded != self.engine.started and status == "ready" and self.memory_state == "working"
              and self.engine.fails < STARTS and self._fits(m)):     # not for ever if loading ends it
            self._preloaded = self.engine.started   # so that the next question does not wait for the card
            self.engine.send("preload")

    def _fits(self, m):
        """True if the whole model in RAM would still leave the reserve free; for a
        model with experts, if its least amount of them would."""
        name = self.running_model()
        if catalog.MODELS[name]["experts"]:
            return self._free_for_experts(name) >= memory.expert_limits(name)[0] * 10 ** 6
        try:
            size = os.path.getsize(self.converters[name].out)
        except OSError:
            return False
        return m["room"] - max(0, size - m["model_resident"]) >= m["reserve"]

    def sample(self):
        m = self.memory_now()     # the experts are shown with the model: not as room, too
        self.history.append({"t": int(time.time()), "room": m["room"] - m["experts"],
                             "model_resident": m["model_resident"] + m["experts"], "temp_c": pi_info()["temp_c"]})

    def watch(self):
        def loop():
            last = 0.0
            while True:
                try:
                    self.tick()
                    if time.monotonic() - last >= HISTORY_STEP:
                        last = time.monotonic()
                        self.sample()
                except Exception as e:
                    print("watch: %s" % e, flush=True)
                time.sleep(TICK)
        if not self.demo:
            self.engine.start()
        threading.Thread(target=loop, daemon=True).start()

    # ---- what the dashboard shows ----

    def state(self):
        base = {"version": VERSION, "demo": bool(self.demo), "settings": self.settings.get(),
                "limits": settings.LIMITS}
        if self.demo:
            base.update(self.demo.state(base["settings"]))
            return base
        status = self.engine.status()
        models = self.models_status()
        name = self.active()
        if not models["in_use"] and any(c.running for c in self.converters.values()):
            status["state"] = "converting"          # nothing can answer until it is done
        with self.log_lock:
            money = cost.summary(base["settings"], self.log, self.total, name)
        base["experts"] = self.experts_status(self.running_model())
        base.update({"cost": money, "api_host": socket.gethostname(), "pi": pi_info(),
                     "memory": self.memory_now(), "engine": status, "models": models, "layers": self.resident()[1], "tests": self.tests.status(),
                     "cores": self.coretest.status(), "debug": self.debug.status(),
                     "history": list(self.history), "requests": list(self.log)[::-1],
                     "toollist": self.keepers[name].status(),
                     "wordlists": self.wordlists.status()})
        return base

    def experts_status(self, name):
        """The dashboard's line about experts, or None for a model without them."""
        spec = catalog.MODELS[name]["experts"]
        if not spec:
            return None
        ram = min(self.room.ram, spec["count"]) if self.engine.pid() else 0
        with self.log_lock:
            last = cost.of_model(self.log, name)[-1:]
        return {"ram_mb": ram * spec["bytes"] // 10 ** 6, "percent": round(100 * ram / spec["count"]),
                "last_mb": last[0].get("card_mb") if last else None}

    def set_debug(self, value):
        if type(value) is not bool:
            raise ValueError("on must be true or false.")
        self.debug.set(value)

    def set_settings(self, new):
        name = new.get("word_list")
        if name not in (None, wordlists.ALL) and not self.demo and not self.wordlists.path(name):
            raise ValueError("Unknown word list.")
        self.settings.set(new)
