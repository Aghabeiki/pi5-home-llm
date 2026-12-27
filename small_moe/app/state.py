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

import answers
import catalog
import chat
import chat_ling
import coretest
import cost
import debuglog
import download
import engine
import keeper
import memory
import model
import sdtest
import tools
import wordlists

VERSION = "0.6.0"
RANGES = {"idle_minutes": (1, 240, 10), "reserve_mb": (300, 3000, 700),
          "read_cores": (0, 4, 0), "write_cores": (0, 4, 0), "expert_mb": (0, 7000, 0), "context": (1024, max(m["context"] for m in catalog.MODELS.values()), 8192)}
HISTORY_STEP, HISTORY_LEN = 30, 120
TICK = 2                        # seconds between two looks at memory
SLOW_BELOW = 2000 * 10 ** 6     # bytes for experts; with less, a model with experts is slow
# a change of model is undone when the engine then cannot start this often in a row
STARTS = 3
SETTLED = 120           # seconds the engine has to live before the change counts as good
SHORT = 100             # letters of the short answer after a home command
LOG_LEN = 50
GONE = 30               # seconds a delete waits for the engine to let go
MAX_TOKENS = 1024
# what "reasoning_effort" means: the model can only think or not
EFFORTS = {"none": False, "minimal": False, "low": True, "medium": True, "high": True, "xhigh": True}
TRY = {"cap": (0, 4), "read_cap": (0, 4), "tile_kb": (16, 512), "prefetch": (0, 4096), "guess": (-1, 4), "exact": (0, 1)}


# the module that writes a model's chat text and reads its tool calls, by catalog "talk"
TALK = {"chat": chat, "chat_ling": chat_ling}


def talking(name):
    """What a request to the engine needs to know of the model's chat form."""
    talk = catalog.MODELS[name]["talk"]
    # the word numbers that are never shown are Gemma's; Ling's engine sends no end words
    return {"talk": talk, "end_words": engine.END_WORDS if talk == "chat" else ()}


def expert_limits(name):
    """(least, all) memory for the experts of a model, in MB."""
    e = catalog.MODELS[name]["experts"]
    return e["least"] * e["bytes"] / 10 ** 6, e["count"] * e["bytes"] / 10 ** 6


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


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def clean_settings(values):
    """Only known keys with good values: whole numbers inside their range, the
    numbers for the cost inside theirs (with decimals), and the currency."""
    out = {}
    for key, (low, high, _) in RANGES.items():
        v = values.get(key)
        if type(v) is int and low <= v <= high:
            out[key] = v
    for key, (low, high, _) in cost.LIMITS.items():
        v = values.get(key)
        if type(v) in (int, float) and low <= v <= high:    # not true/false, NaN or text
            out[key] = v
    if cost.good_currency(values.get("currency")):
        out["currency"] = values["currency"]
    if type(values.get("thinking")) is bool:
        out["thinking"] = values["thinking"]
    v = values.get("short_answer")
    if isinstance(v, str) and len(v) <= SHORT and v.isprintable():
        out["short_answer"] = v.strip()
    return out


DEFAULTS = dict({k: r[2] for k, r in list(RANGES.items()) + list(cost.LIMITS.items())},
                currency=cost.CURRENCY, model=catalog.DEFAULT, short_answer="Done.",
                thinking=True)


class Settings:
    """Options from Home Assistant, overridden by the dashboard form.

    A change on the Home Assistant configuration page wins over an older
    dashboard value. The word list is chosen on the dashboard only.
    """

    def __init__(self, data_dir):
        self.options_file = os.path.join(data_dir, "options.json")
        self.saved_file = os.path.join(data_dir, "settings.json")
        self.lock = threading.Lock()

    def _options(self):
        o = load_json(self.options_file)
        o = dict(o) if isinstance(o, dict) else {}
        if "short_answer" not in o and o.get("confirm_actions") is False:
            o["short_answer"] = ""      # the switch of 0.2.2 that turned "Done." off
        if isinstance(o.get("context"), str) and o["context"].isdecimal():
            o["context"] = int(o["context"])        # Home Assistant gives a choice from a list as text
        return clean_settings(o)

    def _saved(self):
        saved = load_json(self.saved_file)
        return saved if isinstance(saved, dict) else {}

    def take_over(self):
        """The old setting "threads" (up to 0.2.1) becomes both core settings, once."""
        def old(d):
            t = d.get("threads") if isinstance(d, dict) else None
            return t if type(t) is int and 1 <= t <= 4 else None

        saved = self._saved()
        values = saved.get("values") if isinstance(saved.get("values"), dict) else {}
        if "read_cores" in values:
            return
        options = load_json(self.options_file)
        t = old(values) or old(saved.get("options")) or old(options)
        if not t:
            return
        now = self._options()
        # keep the other dashboard values only if the configuration page is unchanged
        before = saved.get("options") if isinstance(saved.get("options"), dict) else {}
        same = all(before.get(k) == now.get(k) for k in ("idle_minutes", "reserve_mb", "context"))
        kept = clean_settings(values) if same else {}
        kept.update(read_cores=t, write_cores=t)
        self._write(now, kept, saved.get("word_list") or wordlists.ALL)

    def _write(self, options, values, word_list, chosen=None):
        """chosen: (model, the configuration page's model at that time); None keeps it."""
        saved = self._saved()
        model_name, option = chosen or (saved.get("model"), saved.get("model_option"))
        data = {"options": options, "values": values, "word_list": word_list}
        if model_name in catalog.MODELS:
            data.update(model=model_name, model_option=option)
        with open(self.saved_file + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(self.saved_file + ".tmp", self.saved_file)

    def _model_option(self):
        raw = load_json(self.options_file)
        name = raw.get("model") if isinstance(raw, dict) else None
        return name if name in catalog.MODELS else catalog.DEFAULT

    def get(self):
        values = dict(DEFAULTS)
        options = self._options()
        values.update(options)
        raw = load_json(self.options_file)      # set on the configuration page only
        values["debug_log"] = isinstance(raw, dict) and raw.get("debug_log") is True
        for key in ("keep_tool_list",):
            values[key] = not (isinstance(raw, dict) and raw.get(key) is False)
        saved = self._saved()
        before = saved.get("options")
        # A setting that an older version did not have counts as its default.
        if (isinstance(before, dict) and isinstance(saved.get("values"), dict)
                and dict(DEFAULTS, **before) == dict(DEFAULTS, **options)):
            values.update(clean_settings(saved["values"]))
        name = saved.get("word_list")
        values["word_list"] = name if isinstance(name, str) else wordlists.ALL
        # The dashboard's model stays until the model on the configuration page changes
        # (other changes there must not switch the model back).
        option = self._model_option()
        chosen = saved.get("model") if saved.get("model_option") == option else None
        values["model"] = chosen if chosen in catalog.MODELS else option
        return values

    def set(self, new):
        new = dict(new)
        name = new.pop("word_list", None)
        wanted = new.pop("model", None)
        if wanted is not None and wanted not in catalog.MODELS:
            raise ValueError("Unknown model.")
        if name is not None and not (isinstance(name, str) and wordlists.NAME.fullmatch(name)):
            raise ValueError("Unknown word list.")
        if (not new and name is None and wanted is None) or len(clean_settings(new)) != len(new):
            if "short_answer" in new:
                raise ValueError("The short answer is one line of at most %d letters." % SHORT)
            if any(k in new for k in list(cost.LIMITS) + ["currency"]):
                raise ValueError("Please enter numbers inside the shown limits, "
                                 "and 1 to 3 letters or a sign as the currency.")
            raise ValueError("Please enter whole numbers inside the shown limits.")
        with self.lock:
            values = self.get()
            values.update(new)
            chosen = values.pop("word_list") if name is None else name
            values.pop("word_list", None)
            values.pop("keep_tool_list")
            values.pop("debug_log")             # has its own switch (debuglog.Debug)
            values.pop("model")
            self._write(self._options(), values, chosen,
                        None if wanted is None else (wanted, self._model_option()))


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
        self.file = os.path.join(data_dir, "tests.json")
        saved = load_json(self.file)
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


def engine_try(value):
    """The API field "sme_try": engine knobs for measuring, checked like the engine does."""
    if not (isinstance(value, dict) and all(
            k in TRY and type(v) is int and TRY[k][0] <= v <= TRY[k][1] for k, v in value.items())):
        raise chat.BadChat("sme_try takes " + ", ".join("%s (%d to %d)" % (k, *r) for k, r in TRY.items())
                           + ", all whole numbers.")
    return value


def rss_anon(pid):
    for line in (read("/proc/%d/status" % pid) or "").splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) * 1024
    return 0


def memory_warnings(name, chosen, space, reserve, limit=0):
    """{words: sentence} for the lengths of a chat (the offered ones and the
    chosen one) with which the model may not fit into `space`, the bytes that
    the rest of the system leaves. Only said, never forbidden.
    limit: the setting "expert_mb", for a model with experts."""
    m, out = catalog.MODELS[name], {}
    if not space:           # unknown
        return out
    for words in {chosen, *(n for n, _ in catalog.contexts(name))}:
        if m["experts"]:
            warning = experts_warning(name, m["ram"] + m["chat_ram"][0] + words * m["chat_ram"][1] + reserve,
                                      space, limit)
            if warning:
                out[words] = warning
            continue
        need = m["ram"] + m["chat_ram"][0] + words * m["chat_ram"][1] + reserve
        if need > space:
            out[words] = ("This may be too much for this Pi: the model, a full chat and the memory "
                          "left free need about %.1f GB; what else runs leaves %.1f GB." % (need / 1e9, space / 1e9))
    return out


def experts_warning(name, base, space, limit):
    """For a model with experts. base: bytes needed besides the experts."""
    least = expert_limits(name)[0] * 10 ** 6
    free = space - base
    if free < least:
        return ("This does not fit this Pi: the model, a full chat, the least it needs of its parts and "
                "the memory left free need about %.1f GB; what else runs leaves %.1f GB."
                % ((base + least) / 1e9, space / 1e9))
    if limit and limit * 10 ** 6 < min(free, SLOW_BELOW):
        return ("This will be slow: “Memory for the model” is set to %d MB; about 2000 MB or more "
                "is good." % limit)
    if free < SLOW_BELOW:
        return ("This will be slow on this Pi: only about %.1f GB are free for the parts the model "
                "reads from the card; 2 GB or more is good." % (free / 1e9))
    return ""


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


def number_of(value, low, high, default, name, whole=False):
    if value is None:
        return default
    if type(value) not in ((int,) if whole else (int, float)) or not low <= value <= high:
        raise chat.BadChat("%s must be a number from %s to %s." % (name, low, high))
    return value


def thinking_of(body, source, setting):
    """(think, who decided) for a request: what it says wins over the setting.
    The chat box here says nothing."""
    said = wants_thinking(body, None) if source == "api" else None
    if said is None:
        return setting, "%s, setting" % ("on" if setting else "off")
    return said, "%s, asked" % ("on" if said else "off")


def wants_thinking(body, default):
    """What the request says about thinking; unknown values count as nothing said."""
    def effort(v):
        return EFFORTS.get(v) if isinstance(v, str) else None

    def switch(d, key):
        return d[key] if isinstance(d, dict) and type(d.get(key)) is bool else None

    reasoning = body.get("reasoning")
    for said in (effort(body.get("reasoning_effort")),
                 effort(reasoning.get("effort")) if isinstance(reasoning, dict) else None,
                 switch(reasoning, "enabled"),
                 switch(body.get("chat_template_kwargs"), "enable_thinking")):
        if said is not None:
            return said
    return default


class UnknownModel(ValueError):
    """A request named a model that is not ready here."""


class Asked:
    """A request that was handed to the engine."""

    def __init__(self, job, limit, fields, tool_list, forced, confirm="", inside=False,
                 talk=chat, offered=(), context=0):
        self.job, self.limit, self.fields = job, limit, fields
        self.context = context      # of the model that answers
        self.talk, self.tool_list = talk, offered       # the module the text was written with
        self.names = {t["function"]["name"] for t in tool_list}
        self.forced = forced        # the calls are written in the engine's form
        self.confirm = confirm      # sentence for an empty answer after an action, or ""
        self.inside = inside        # the prompt ends inside a thought


class App:
    def __init__(self, data_dir, demo=False, pibench="/usr/local/bin/pibench",
                 sme="/usr/local/bin/sme", files=None, pauses=engine.PAUSES, host=download.HOST):
        """files: {model: files to download} in place of the catalog's, for tests."""
        os.makedirs(data_dir, exist_ok=True)
        self.settings = Settings(data_dir)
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
        used = load_json(self.used_file)
        self._used = used = used if isinstance(used, dict) else {}
        known = lambda v: v if v in catalog.MODELS else None
        self._model, self._last = None, known(used.get("model"))
        self._previous, self._trial = known(used.get("previous")), used.get("trial") is True
        self._by, self._why, self._at = "start", "", 0      # who asked for it, and when
        self.model_problem = used.get("problem") if isinstance(used.get("problem"), str) else ""
        self.model_lock = threading.RLock()
        self._lent = None               # runs for one waiting request, without being "in use"
        self._going = None              # is being deleted
        self._layers = {}               # model: (file stamp, layers)
        self.tests = Tests(data_dir, self.source_in_use, pibench)
        self.wordlists = wordlists.Wordlists(os.path.join(data_dir, "wordlists"), self.gguf,
                                             self._list_built, self.vocabulary)
        self.sme = sme
        self._engine_hash = (None, "")
        self.memory_state = "working"
        keeper.take_over(data_dir, catalog.MODELS)
        self.keepers = {name: self._keeper(data_dir, name) for name in catalog.MODELS}
        # the memory for experts, and how many experts the engine says it has in RAM
        self.room, self.room_lock = memory.ExpertRoom(), threading.Lock()
        self.experts_ram = 0
        self.debug = debuglog.Debug(data_dir, lambda: self.settings.get()["debug_log"], self.debug_start)
        self.system = debuglog.System()
        self.engine = engine.Engine(self.command, self._log, self._may_start, pauses=pauses,
                                    keeper=lambda: self.keeper, knobs=self.knobs, debug=self.debug,
                                    sampler=self.sampler, room=self.expert_room,
                                    on_experts=self._experts_said, choose=self.choose)
        self.coretest = coretest.CoreTest(self.engine, report, self._test_talk)
        self.demo = Demo() if demo else None
        self.history = collections.deque(maxlen=HISTORY_LEN)
        self.log_file = os.path.join(data_dir, "requests.json")
        entries, self.total = cost.load(load_json(self.log_file), time.time())
        self.log = collections.deque(entries, maxlen=LOG_LEN)
        self.log_lock = threading.Lock()
        self._resident = (0.0, None, 0, None)
        self._fails = 0
        self._list_stamp = None
        self._preloaded = False         # the model was asked for once after the start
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
            if fresh and name == self._used.get("model") and by == self._used.get("by") != "start":
                self._at = self._used.get("at") or self._at     # asked for before the restart
                self._save_used()
            return name

    def _take(self, name, by, why=""):
        """Make `name` the model in use. self.model_lock is held."""
        old = self._model or self._last
        self._model, self._last = name, name
        self._by, self._why, self._at = by, why, int(time.time())
        if old != name:             # the engine starts again by itself (other file)
            if old:
                self.coretest.result = None             # measured with the other model
                self._preloaded = False
                self._resident = (0.0, None, 0, None)
                self.engine.forgive()
            self._previous = old if old and self.ready(old) else None
            self._trial, self._fails = why != "failed", 0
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
        return TALK[catalog.MODELS[name]["talk"]], dict(talking(name), model=name)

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
        try:
            self._stop_engine_of(name)
            if not self.downloaders[name].delete(keep=self.helpers_in_use(name)):
                return False
            for path in (converter.out, converter.out + ".part", converter.out + ".use"):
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
        finally:
            self._going = None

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
                "warnings": memory_warnings(name, context, space, s["reserve_mb"] * 10 ** 6,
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
        name = self.in_use()
        if not name or not self._trial:
            return
        if self.engine.fails >= STARTS and self.running_model() == name:
            self._go_back(name)
            return
        if self.engine.fails > self._fails:
            self._preloaded = False     # try at once again, not at the next question
        self._fails = self.engine.fails
        if self.engine.pid() and not self.engine.fails and time.monotonic() - self.engine.started > SETTLED:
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
            self.model_problem = ("“%s” did not start %d times in a row, so the app went back to "
                                  "“%s”. %s The log page has the engine’s own message."
                                  % (names[0], STARTS, names[1], self.engine.error.split(". ")[0] + "."))
            print(self.model_problem, flush=True)
            if start == failed:     # else it would be tried again after every start of the app
                self.settings.set({"model": other})
            self._take(other, "fallback", "failed")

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
               "settings": {k: v for k, v in s.items() if type(v) in (int, bool)},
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
        if self.settings.get()["word_list"] == name:
            self.engine.restart()
        elif use:
            self.settings.set({"word_list": name})      # other arguments: the engine starts again

    # ---- requests ----

    def ask(self, body, source):
        """Check a request and hand it to the engine."""
        name, named = self.model_for(body.get("model"))     # first: nothing is queued for a wrong name
        model_spec = catalog.MODELS[name]
        talk = TALK[model_spec["talk"]]       # kept until the answer is finished
        tool_list = tools.check(body.get("tools"))
        choice = body.get("tool_choice") or "auto"
        only = None
        if isinstance(choice, dict):
            f = choice.get("function")
            only = f.get("name") if isinstance(f, dict) else None
            if choice.get("type") != "function" or only not in [t["function"]["name"] for t in tool_list]:
                raise tools.BadTools("tool_choice names no tool of this request.")
        elif choice not in ("auto", "none", "required"):
            raise tools.BadTools("tool_choice must be auto, none, required or one function.")
        elif choice == "required" and not tool_list:
            raise tools.BadTools("tool_choice is required, but there are no tools.")
        if choice == "none":
            tool_list = []
        form = body.get("response_format") or {"type": "text"}
        if not isinstance(form, dict) or form.get("type") not in ("text", "json_schema"):
            raise tools.BadTools("response_format must be text or json_schema.")
        schema = None
        if form["type"] == "json_schema":
            if tool_list:
                raise tools.BadTools("Use tools or a json_schema, not both.")
            inner = form.get("json_schema")
            schema = inner.get("schema") if isinstance(inner, dict) else None
        settings = self.settings.get()
        thinking, think = thinking_of(body, source, settings["thinking"])
        text = talk.render(body.get("messages"), tool_list, thinking)
        usual = model_spec["sampling"]        # the maker's, when the request says nothing
        most = self.context_of(name)
        limit = body.get("max_completion_tokens", body.get("max_tokens"))
        default = MAX_TOKENS * 4 if thinking else MAX_TOKENS     # thoughts count too
        limit = min(number_of(limit, 1, 10 ** 6, default, "max_tokens", whole=True), most)
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else stop
        if not (isinstance(stop, list) and len(stop) <= 4
                and all(isinstance(t, str) and 0 < len(t) <= 100 for t in stop)):
            raise chat.BadChat("stop must be up to 4 short texts.")
        fields = {"text": text, "max": limit,
                  "temp": number_of(body.get("temperature"), 0, 2, usual["temperature"], "temperature"),
                  "top_k": number_of(body.get("top_k"), 0, 1000, usual["top_k"], "top_k", whole=True),
                  "top_p": number_of(body.get("top_p"), 0, 1, usual["top_p"], "top_p"), "stop": stop}
        if "sme_try" in body:
            fields["try"] = engine_try(body["sme_try"])
        allowed = [t for t in tool_list if only in (None, t["function"]["name"])]
        if form["type"] == "json_schema":
            fields["choices"] = talk.tools.choices_json(schema)
        elif allowed and choice != "auto":      # with "auto" the model writes freely
            fields["choices"] = talk.tools.choices_calls(allowed)
        if thinking and "choices" in fields:
            # A form leaves no room for thoughts. The start stays as with thinking, so
            # that nothing is read again, and the thought is closed at once.
            fields["text"] += (talk.THOUGHT_END if text.endswith(talk.THOUGHT)
                               else talk.THOUGHT + talk.THOUGHT_END)
        if self.memory_state == "danger":
            raise engine.Unavailable("Too little memory is free. Try again later.")
        forced = "choices" in fields and form["type"] == "text"
        confirm = ""
        if schema is None:
            confirm = answers.confirmation(body["messages"], self.settings.get()["short_answer"])
        head = talk.beginning(body["messages"], tool_list, thinking) if tool_list else None
        # an engine that cannot go back is told where system text and tools end
        if not model_spec["back"] and (tool_list or body["messages"][0]["role"] in ("system", "developer")):
            beginning = head or talk.beginning(body["messages"], tool_list, thinking)
            fields["mark"] = len(beginning.encode("utf-8", "replace"))
        self.coretest.stop()
        job = self.engine.submit(fields, source, head, model=name, named=named, think=think,
                                 **talking(name))
        return Asked(job, limit, fields, allowed, forced, confirm,
                     fields["text"].endswith(talk.THOUGHT), talk, tool_list, most)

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
        if self._trial and entry["model"] == self._model:
            self._trial = False             # it answered: the change is good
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
        experts = min(self.experts_ram * spec["bytes"], own) if spec else 0
        return {"total": total, "available": available, "model_resident": resident, "experts": experts,
                "engine_own": own - experts, "room": available - resident + experts, "reserve": reserve,
                "psi_some10": psi, "state": self.memory_state}

    # ---- memory for experts ----

    def _experts_said(self, numbers):
        """What the engine says of its experts; None: it has none."""
        ram = numbers.get("ram") if isinstance(numbers, dict) else None
        if numbers is None:
            self.experts_ram = 0
        elif type(ram) is int and ram >= 0:
            self.experts_ram = ram

    def _free_for_experts(self, name):
        """Bytes left for experts: what is free without the engine, minus the reserve,
        the prepared file, a full chat and a little to spare."""
        s, m = self.settings.get(), catalog.MODELS[name]
        pid = self.engine.pid()
        try:
            size = os.path.getsize(self.converters[name].out)
        except OSError:
            size = m["ram"]
        return (meminfo()[1] + (rss_anon(pid) if pid else 0) - s["reserve_mb"] * 10 ** 6 - size
                - m["chat_ram"][0] - self.context_of(name) * m["chat_ram"][1] - memory.SPARE)

    def _expert_ceiling(self, name):
        return memory.experts_room(self._free_for_experts(name), self.settings.get()["expert_mb"],
                                   *expert_limits(name))

    def expert_room(self, args):
        """MB for the experts of the engine started with args, or None without experts."""
        name = next((n for n in catalog.MODELS if args[2] == self.converters[n].out), None)
        if not name or not catalog.MODELS[name]["experts"]:
            return None
        s = self.settings.get()
        key = (name, s["context"], s["expert_mb"], s["reserve_mb"])
        with self.room_lock:
            if key != self.room.key:        # another model or other settings
                self.room.start(key, self._expert_ceiling(name))
            return self.room.mb

    def _watch_experts(self):
        args = self.engine.args
        if not self.engine.pid() or not args or self.expert_room(args) is None:
            return
        name = self.running_model()
        available = meminfo()[1]
        if not available:
            return
        ceiling = self._expert_ceiling(name)
        with self.room_lock:
            before = self.room.mb
            mb = self.room.tick(time.monotonic(), available - min(self.resident()[0], available),
                                self.settings.get()["reserve_mb"] * 10 ** 6, ceiling,
                                expert_limits(name)[0], grow=not self.engine.quiet)
        if mb < before:
            self.experts_ram = min(self.experts_ram, mb * 10 ** 6 // catalog.MODELS[name]["experts"]["bytes"])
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
        if self._list_stamp and stamp and stamp[0] == self._list_stamp[0] and stamp != self._list_stamp:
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
        elif (not self._preloaded and status == "ready" and self.memory_state == "working"
              and self._fits(m)):
            self._preloaded = True      # so that the first question does not wait for the card
            self.engine.send("preload")

    def _fits(self, m):
        """True if the whole model in RAM would still leave the reserve free; for a
        model with experts, if its least amount of them would."""
        name = self.running_model()
        if catalog.MODELS[name]["experts"]:
            return self._free_for_experts(name) >= expert_limits(name)[0] * 10 ** 6
        try:
            size = os.path.getsize(self.converters[name].out)
        except OSError:
            return False
        return m["room"] - max(0, size - m["model_resident"]) >= m["reserve"]

    def sample(self):
        m = self.memory_now()
        self.history.append({"t": int(time.time()), "room": m["room"],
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
        base = {"version": VERSION, "demo": bool(self.demo), "settings": self.settings.get()}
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
        base.update({"cost": money, "api_host": socket.gethostname(), "pi": pi_info(), "memory": self.memory_now(), "engine": status,
                     "models": models, "layers": self.resident()[1], "tests": self.tests.status(),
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
        ram = min(self.experts_ram, spec["count"]) if self.engine.pid() else 0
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


class Demo:
    """Made-up data, clearly marked on the page. Nothing is measured here."""

    TOTAL = 7944 << 20
    ANSWER = "This is demo data. No model is running, so this text is not an answer."
    THOUGHT = "A made-up thought, to show where the model's thoughts would be."
    # one of each: in use (asked for by a program), ready, downloading, not downloaded
    IN_USE, READY, COMING = "gemma-4-e4b", "gemma-4-e2b", "gemma-4-e2b-mobile"

    def __init__(self):
        self.asked = int(time.time()) - 600

    def state(self, settings):
        if not cost.filled(settings):       # made-up prices, so that there is something to see
            settings = dict(settings, power_price=0.3, device_price=150)
        now = int(time.time())
        history = [{"t": now - (119 - i) * HISTORY_STEP, "room": int(2.2e9 + 3e8 * ((i // 20) % 2)),
                    "model_resident": 14 * 10 ** 8, "temp_c": 52.0 + (i % 17) / 3} for i in range(120)]
        room = history[-1]["room"]
        name = self.IN_USE
        steps = catalog.MODELS[name]["layers"]
        ram = catalog.MODELS[name]["ram"]
        for point in history:
            point["model_resident"] = ram
        requests = [{"t": now - 60 * i, "from": "chat" if i % 2 else "api", "model": name, "read": 120 + 7 * i, "cached": 300,
                     "written": 40 + 11 * i, "thought": 25 * i if i % 2 == 0 else 0,
                     "think": "on, asked" if i % 2 == 0 else "off, setting", "read_s": 1.5, "write_s": 4.0 + i, "draft_n": 30, "draft_ok": 18}
                    for i in range(1, 5)]
        total = {"read_s": 2900, "write_s": 9800, "words": 512000, "answers": 640, "since": now - 30 * 86400}
        return {"settings": settings, "cost": cost.summary(settings, requests, total, name),
                "pi": {"model": "Raspberry Pi 5 (demo)", "cores": 4, "temp_c": history[-1]["temp_c"],
                       "mhz": 2400, "load": 0.8, "throttled": 0},
                "experts": None,
                "memory": {"total": self.TOTAL, "available": room + ram,
                           "model_resident": ram, "experts": 0, "engine_own": 2 * 10 ** 8, "room": room,
                           "reserve": 7 * 10 ** 8, "psi_some10": 0.4, "state": "working"},
                "engine": {"state": "ready", "error": "", "waiting": 0},
                "models": demo_models(settings, self.asked),
                "layers": [1.0] * (steps * 5 // 7) + [0.5] * 4 + [0.0] * (steps - steps * 5 // 7 - 4),
                "history": history, "requests": requests,
                "debug": {"on": False, "left_s": 0},
                "cores": {"running": False, "progress": "", "problem": "", "result": coretest.summary(
                    {(kind, c): [v, v * (1.2 if (kind, c) == ("write", 4) else 1.02)]
                     for kind, values in (("read", (40, 74, 96, 108)), ("write", (9, 15, 13, 11, 14.8)))
                     for c, v in zip((1, 2, 3, 4, 0), values)})},
                "wordlists": {"lists": [{"name": "latin", "words": 170000}], "building": False,
                              "error": "", "total": 262144, "extra": "", "scanning": False,
                              "scripts": [{"id": i, "name": n, "words": w} for i, n, w in (
                                  ("latin", "Latin", 160000), ("han", "Han", 20000),
                                  ("cyrillic", "Cyrillic", 16000), ("arabic", "Arabic", 9000),
                                  ("other", "Other", 800))]},
                "tests": {"running": False, "progress": "", "results": demo_results()}}


def demo_models(settings, asked):
    out = {"start": Demo.READY, "in_use": Demo.IN_USE, "by": "program", "why": "", "at": asked,
           "default": catalog.DEFAULT, "free": 41 * 10 ** 9, "problem": "", "all": {}}
    for name, m in catalog.MODELS.items():
        size = m["size"] + (m["helper"][2] if m["helper"] else 0)
        here, coming = name in (Demo.IN_USE, Demo.READY), name == Demo.COMING
        have = size if here else size * 34 // 100 if coming else 0
        context = min(settings["context"], m["context"])
        out["all"][name] = {
            "name": m["name"], "download": size, "card": size + m["prepared_size"], "ram": m["ram"],
            "context": context, "contexts": catalog.contexts(name), "note": m["note"],
            "warnings": memory_warnings(name, context, Demo.TOTAL, settings["reserve_mb"] * 10 ** 6,
                                        settings["expert_mb"]),
            "experts": bool(m["experts"]), "ready": here, "downloaded": here, "missing": size - have,
            "short": 0, "on_card": size + m["prepared_size"] if here else have, "preparing": False,
            "downloading": coming, "state": "done" if here else "downloading" if coming else "idle",
            "have": have, "speed": 11 * 10 ** 6 if coming else 0,
            "eta_s": (size - have) // (11 * 10 ** 6) if coming else None, "problem": "",
            "prepare_failed": False,
            "next": Demo.READY if name != Demo.READY else Demo.IN_USE}
    return out


def demo_results():
    out = [{"test": "ram_read", "threads": t, "gbs": v} for t, v in zip((1, 2, 3, 4), (13.5, 12.6, 11.4, 10.4))]
    for name, values in (("write_q4", (5.1, 8.9, 9.6, 9.8)), ("write_q3", (4.4, 8.1, 9.4, 9.9))):
        for t, v in zip((1, 2, 3, 4), values):
            out.append({"test": name, "threads": t, "gbs": v,
                        "gmacs": round(v * (2 if name == "write_q4" else 8 / 3), 1)})
    for t in (1, 4):
        for kb, v in zip((32, 64, 96, 128, 160, 224, 320, 448, 640), (22, 24, 27, 28, 28, 27, 24, 20, 18)):
            out.append({"test": "tile_q4", "kb": kb, "threads": t, "gmacs": v * t})
    for n, v in zip((0, 256, 512, 1024, 2048), (7.9, 8.3, 8.8, 8.9, 8.6)):
        out.append({"test": "prefetch", "bytes": n, "gbs": v})
    out.append({"test": "sd_read", "kb": 448, "mbs": 88.0, "ms": 5.2, "direct": True, "source": "model file"})
    return out
