"""The "Debug log" switch: numbers that help to make the engine faster.

Lines look like `debug <kind> {json}`, never longer than 300 characters. Only
numbers, true, false, null and a few fixed labels go into them, never a text: no
chat, no tool or device names. The switch turns itself off after 24 hours.
"""
import json
import math
import os
import re
import threading
import time

import catalog

HOURS = 24
LINE = 300
EVERY = 1.0             # seconds between two samples while the engine works
KEY = re.compile(r"[a-z0-9_]{1,40}")
# the only texts that may be a value: labels the engine writes itself
LABELS = ("read", "write", "matrix", "helper_matrix", "sketch")
MODELS = tuple(catalog.MODELS)     # written by the app, in the "start" line


def numbers_only(value, depth=0):
    """(a copy with nothing but numbers, booleans, null, LABELS, lists and plain keys; dropped count)."""
    if value is None or type(value) in (bool, int) or (type(value) is str and value in LABELS + MODELS):
        return value, 0
    if type(value) is float and math.isfinite(value):
        return value, 0
    if isinstance(value, (list, dict)) and depth < 8:
        out, dropped = [] if isinstance(value, list) else {}, 0
        for key, item in (enumerate(value) if isinstance(value, list) else value.items()):
            if isinstance(value, dict) and not KEY.fullmatch(key):
                dropped += 1
                continue
            clean, n = numbers_only(item, depth + 1)
            dropped += n
            if clean is _DROP:
                continue
            if isinstance(out, list):
                out.append(clean)
            else:
                out[key] = clean
        return out, dropped
    return _DROP, 1


_DROP = object()


def _pieces(key, value, room):
    """(key, value) pairs that each fit in one line: nested keys become a.b, long lists a@12."""
    short = len(json.dumps({key: value}, separators=(",", ":"))) <= room
    if short:
        yield key, value
    elif isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, (list, dict)) for v in value)):
        for k, v in (value.items() if isinstance(value, dict) else enumerate(value)):
            yield from _pieces("%s.%s" % (key, k), v, room)
    elif isinstance(value, list):
        at = 0
        while at < len(value):
            n = 1
            while at + n < len(value) and len(json.dumps(
                    {"%s@%d" % (key, at): value[at:at + n + 1]}, separators=(",", ":"))) <= room:
                n += 1
            yield "%s@%d" % (key, at), value[at:at + n]
            at += n


def lines(kind, number, value):
    """The log lines for one value. number: the request's id, or None."""
    head = "debug %s " % kind
    first = {} if number is None else {"id": number}
    room = LINE - len(head) - len(json.dumps(first, separators=(",", ":")))

    def text(data):
        return head + json.dumps(data, separators=(",", ":"))

    if len(text(dict(first, **value))) <= LINE:
        return [text(dict(first, **value))]
    out, line = [], dict(first)
    for key, v in value.items():
        for k, piece in _pieces(key, v, room):
            if len(text(dict(line, **{k: piece}))) > LINE and len(line) > len(first):
                out.append(text(line))
                line = dict(first)
            if len(text(dict(line, **{k: piece}))) <= LINE:
                line[k] = piece
    if len(line) > len(first):
        out.append(text(line))
    return out


class Debug:
    def __init__(self, folder, option, start=lambda: {}, clock=time.time, out=None):
        """option(): the switch on the configuration page. start(): the "start" line's values."""
        self.file = os.path.join(folder, "debug.json")
        self.option, self.start, self.clock = option, start, clock
        self.out = out or (lambda text: print(text, flush=True))
        self.lock = threading.Lock()
        self.told = False               # the "start" line was written since it is on
        self.saved = {"on": False, "since": 0, "option": False}
        try:
            with open(self.file) as f:
                d = json.load(f)
            if type(d["on"]) is bool and type(d["option"]) is bool and type(d["since"]) in (int, float):
                self.saved = d
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save(self, **change):
        self.saved = dict(self.saved, **change)
        try:
            with open(self.file + ".tmp", "w") as f:
                json.dump(self.saved, f)
            os.replace(self.file + ".tmp", self.file)
        except OSError as e:
            print("debug switch: %s" % e, flush=True)

    def on(self):
        with self.lock:
            now, option = self.clock(), self.option()
            if option != self.saved["option"]:          # changed on the configuration page
                self._save(on=option, option=option, since=now)
            if self.saved["on"]:
                if now < self.saved["since"]:           # the clock went back
                    self._save(since=now)
                elif now - self.saved["since"] >= HOURS * 3600:
                    self._save(on=False)
                    self.out('debug off {"after_h":%d}' % HOURS)
            on, first = self.saved["on"], self.saved["on"] and not self.told
            self.told = on
        if first:
            self.line("start", None, self.start())
        return on

    def set(self, value):
        with self.lock:
            self._save(on=value, since=self.clock(), option=self.option())
        self.on()

    def status(self):
        on = self.on()
        left = self.saved["since"] + HOURS * 3600 - self.clock() if on else 0
        return {"on": on, "left_s": max(0, int(left))}

    def line(self, kind, number, value):
        """Write one value, if the switch is on. Anything but numbers is dropped."""
        if not (self.saved["on"] and isinstance(kind, str) and KEY.fullmatch(kind)):
            return
        clean, dropped = numbers_only(value if isinstance(value, dict) else {"v": value})
        for text in lines(kind, number, clean):
            self.out(text)
        if dropped:
            for text in lines("dropped", number, {"values": dropped}):
                self.out(text)


# ---- what the system does while the engine works ----

def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("ascii", "replace")
    except OSError:
        return ""


class System:
    """The counters of Linux. A value that cannot be read is left out."""

    def __init__(self, root="/"):
        self.root = root

    def path(self, *parts):
        return os.path.join(self.root, *parts)

    def cores(self):
        """{core: busy ticks}"""
        out = {}
        for line in _read(self.path("proc/stat")).splitlines():
            f = line.split()
            if f and re.fullmatch(r"cpu\d+", f[0]) and len(f) > 8:
                t = [int(x) for x in f[1:9]]
                out[int(f[0][3:])] = sum(t) - t[3] - t[4]       # without idle and iowait
        return out

    def threads(self, pid):
        """{thread: (ticks, core it last ran on)} of the engine."""
        out = {}
        try:
            names = os.listdir(self.path("proc", str(pid), "task"))
        except OSError:
            return out
        for name in names:
            f = _read(self.path("proc", str(pid), "task", name, "stat")).rpartition(")")[2].split()
            if len(f) > 36:
                out[name] = (int(f[11]) + int(f[12]), int(f[36]))
        return out

    def mhz(self):
        out = []
        for i in range(os.cpu_count() or 1):
            v = _read(self.path("sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq" % i)).strip()
            if v.isdigit():
                out.append(int(v) // 1000)
        return out

    def temp(self):
        v = _read(self.path("sys/class/thermal/thermal_zone0/temp")).strip()
        return int(v) / 1000 if v.isdigit() else None

    def throttled(self):
        try:
            return int(_read(self.path("sys/devices/platform/soc/soc:firmware/get_throttled")).strip(), 16)
        except ValueError:
            return None

    def available(self):
        m = re.search(r"MemAvailable:\s+(\d+)", _read(self.path("proc/meminfo")))
        return int(m.group(1)) * 1024 if m else None

    def pressure(self, what):
        m = re.search(r"some avg10=([\d.]+)", _read(self.path("proc/pressure", what)))
        return float(m.group(1)) if m else None

    def engine_read(self, pid):
        m = re.search(r"^read_bytes: (\d+)", _read(self.path("proc", str(pid), "io")), re.M)
        return int(m.group(1)) if m else None

    def disk_read(self):
        """Bytes read from all disks (whole devices, not their partitions)."""
        try:
            disks = {d for d in os.listdir(self.path("sys/block")) if not d.startswith(("loop", "ram", "zram"))}
        except OSError:
            return None
        rows = [line.split() for line in _read(self.path("proc/diskstats")).splitlines()]
        found = [int(f[5]) for f in rows if len(f) > 5 and f[2] in disks]
        return sum(found) * 512 if found else None


class Sampler:
    """Looks once a second while one answer is made; stop() gives the numbers."""

    def __init__(self, pid, system, resident=lambda: None, held=lambda: 0, every=EVERY):
        """resident(): bytes of the model in RAM. held: the same, for "room" (cheap)."""
        self.pid, self.system, self.resident, self.held, self.every = pid, system, resident, held, every
        self.clock_ticks = os.sysconf("SC_CLK_TCK")
        self.done = threading.Event()
        self.seen = {k: [] for k in ("mhz", "temp", "avail", "room", "psi_mem", "psi_cpu", "psi_io")}
        self.engine_ticks = {}
        self.begun = time.monotonic()
        self.throttled = None
        self.first = (system.cores(), system.engine_read(pid), system.disk_read(), resident())
        self.threads = system.threads(pid)
        self._sample()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.done.wait(self.every):
            self._sample()

    def _sample(self):
        s = self.system
        now = s.threads(self.pid)
        for name, (ticks, core) in now.items():
            before = self.threads.get(name, (ticks, core))[0]
            self.engine_ticks[core] = self.engine_ticks.get(core, 0) + max(0, ticks - before)
        self.threads = now
        available = s.available()
        for key, value in (("temp", s.temp()), ("avail", available),
                           ("room", None if available is None else available - self.held()),
                           ("psi_mem", s.pressure("memory")), ("psi_cpu", s.pressure("cpu")),
                           ("psi_io", s.pressure("io"))):
            if value is not None:
                self.seen[key].append(value)
        self.seen["mhz"] += s.mhz()
        t = s.throttled()
        if t is not None:
            self.throttled = (self.throttled or 0) | t

    def stop(self):
        self.done.set()
        self.thread.join(5)
        self._sample()
        s, seen = self.system, self.seen
        cores, read, disk, resident = self.first
        seconds = max(time.monotonic() - self.begun, 1e-3)
        out = {"s": round(seconds, 2)}
        after = s.cores()
        if cores and after:
            share = 100.0 / (seconds * self.clock_ticks)
            ids = sorted(set(cores) & set(after))
            out["core_engine_pct"] = [round(self.engine_ticks.get(i, 0) * share) for i in ids]
            out["core_other_pct"] = [max(0, round((after[i] - cores[i] - self.engine_ticks.get(i, 0)) * share))
                                     for i in ids]
        if seen["mhz"]:
            v = seen["mhz"]
            out["mhz"] = [min(v), sum(v) // len(v), max(v)]
        if seen["temp"]:
            out["temp_first"], out["temp_max"] = seen["temp"][0], max(seen["temp"])
        if self.throttled is not None:
            out["throttled"] = self.throttled
        for key in ("avail", "room"):
            if seen[key]:
                out[key + "_mb_min"] = min(seen[key]) // 10 ** 6
        for key in ("psi_mem", "psi_cpu", "psi_io"):
            if seen[key]:
                out[key] = max(seen[key])
        for key, before, now in (("engine_read_mb", read, s.engine_read(self.pid)),
                                 ("disk_read_mb", disk, s.disk_read())):
            if before is not None and now is not None:
                out[key] = round((now - before) / 1e6, 1)
        for key, value in (("model_mb_before", resident), ("model_mb_after", self.resident())):
            if value is not None:
                out[key] = value // 10 ** 6
        return out
