"""Memory rules.

level() and Policy decide when the engine gives its weight pages back, ExpertRoom how much
memory the experts of a model get. They do no input or output. Pages asks which part of a
file is in RAM.
"""
import ctypes
import mmap
import os
import threading

import catalog

GB = 10 ** 9
DANGER = 3 * GB // 10        # below this room new requests are refused
PSI_LIMIT = 5.0              # percent, "some avg10"

# The memory for the experts of a model that has them, in MB.
STEP = 50                    # it changes in whole steps
MARGIN = 100 * 10 ** 6       # taken away besides what is missing
MORE = 300 * 10 ** 6         # this much above the reserve before it grows again
CALM = 60                    # seconds it has to be that way
SPARE = 150 * 10 ** 6        # kept above the reserve
SETTLE = 6                   # seconds for the engine to act before it shrinks again
SLOW_BELOW = 2000 * 10 ** 6  # bytes for experts; with less, a model with experts is slow


def steps(mb, up=False):
    return (int(mb) + (STEP - 1 if up else 0)) // STEP * STEP


def level(room, psi, reserve):
    """Plain memory level."""
    if room < DANGER:
        return "danger"
    if room < reserve or psi > PSI_LIMIT:
        return "pressure"
    return "ok"


class Policy:
    """States: working, quiet, pressure, danger."""

    def __init__(self, idle_minutes=10, reserve=700 * 10 ** 6):
        self.idle = idle_minutes * 60
        self.reserve = reserve

    def tick(self, room, psi, idle, busy, given_back):
        """Return (state, True if the engine should give the weights back now).

        idle: seconds without a request. busy: a request runs or waits.
        given_back: the engine has already given them back.
        """
        low = level(room, psi, self.reserve)
        # Reading the model back from the card takes a while on a Pi: after the
        # idle time it is given back only when room is short (room: without it).
        quiet = not busy and idle >= self.idle and room < 2 * self.reserve
        if low != "ok":
            state = low
        else:
            state = "quiet" if quiet or (given_back and not busy) else "working"
        return state, not busy and not given_back and (quiet or low != "ok")


def expert_limits(name):
    """(least, all) memory for the experts of a model, in MB."""
    e = catalog.MODELS[name]["experts"]
    return e["least"] * e["bytes"] / 10 ** 6, e["count"] * e["bytes"] / 10 ** 6


def experts_free(name, available, size, reserve, context):
    """Bytes left for the experts: available (what is free without the engine) minus the reserve,
    the prepared file, full chats for a context of `context` words and a little to spare."""
    return available - reserve - size - catalog.chat_bytes(name, context) - SPARE


def experts_room(free, limit, least, most):
    """The automatic amount, or a fixed one (limit, 0 = none), in MB between least and most.

    free: bytes left for the experts.
    """
    low, high = steps(least, True), steps(most, True)
    return max(low, min(high, limit or steps(max(0, free) / 10 ** 6)))


class ExpertRoom:
    """What the engine is told: less at once when memory gets short, more only
    after it was free for a while, so that it does not go back and forth."""

    def __init__(self):
        self.mb, self.key = None, None
        self.ample, self.shrunk = None, None
        self.ram = 0                # experts the engine says it has in RAM
        self.lock = threading.Lock()

    def said(self, numbers):
        """What the engine says of its experts; None: it has none."""
        ram = numbers.get("ram") if isinstance(numbers, dict) else None
        if numbers is None:
            self.ram = 0
        elif type(ram) is int and ram >= 0:
            self.ram = ram

    def amount(self, key, ceiling):
        """MB for the experts. key: model and settings; a new one begins with `ceiling`."""
        with self.lock:
            if key != self.key:
                self.start(key, ceiling)
            return self.mb

    def at_most(self, fits):
        """No more than `fits` MB, for an engine that holds nothing."""
        with self.lock:
            self.mb = min(self.mb, fits)
            return self.mb

    def start(self, key, mb):
        """A new model or new settings: begin with mb."""
        self.key, self.mb = key, mb
        self.ample, self.shrunk = None, None

    def tick(self, now, free, reserve, ceiling, least, grow=True, fits=None):
        """free: bytes free without giving experts back. ceiling: the most, in MB.
        fits: the MB that fit now, where a smaller amount ends at the latest."""
        with self.lock:
            return self._tick(now, free, reserve, ceiling, least, grow, fits)

    def _tick(self, now, free, reserve, ceiling, least, grow, fits):
        if free < reserve:
            self.ample = None
            if self.shrunk is None or now - self.shrunk >= SETTLE:
                less = steps(self.mb - (reserve - free + MARGIN) / 10 ** 6)
                if fits is not None:    # what was told may be far above what is loaded
                    less = min(less, fits)
                less = max(steps(least, True), less)
                if less < self.mb:
                    self.mb, self.shrunk = less, now
        elif grow and free >= reserve + MORE and self.mb < ceiling:
            if self.ample is None:
                self.ample = now
            elif now - self.ample >= CALM:
                more = min(ceiling, steps(self.mb + (free - reserve - SPARE) / 10 ** 6))
                self.mb, self.ample = max(self.mb, more), None
        else:
            self.ample = None
        return self.mb

    def cut(self, each):
        """The engine was told less: it cannot hold more than that. each: bytes of one expert."""
        self.ram = min(self.ram, self.mb * 10 ** 6 // each)


def memory_warnings(name, chosen, space, reserve, limit=0):
    """{words: sentence} for the lengths of a chat (the offered ones and the
    chosen one) with which the model may not fit into `space`, the bytes that
    the rest of the system leaves. Only said, never forbidden.
    limit: the setting "expert_mb", for a model with experts."""
    m, out = catalog.MODELS[name], {}
    if not space:           # unknown
        return out
    for words in {chosen, *(n for n, _ in catalog.contexts(name))}:
        need = m["ram"] + catalog.chat_bytes(name, words) + reserve
        if m["experts"]:
            warning = experts_warning(name, need, space, limit)
            if warning:
                out[words] = warning
            continue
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


def resident(path, ranges=()):
    """(bytes of the file that are in RAM, share of each (offset, length) of it)."""
    pages = Pages(path)
    try:
        return pages.resident(), [round(min(1.0, pages.resident(off, n) / n), 2) for off, n in ranges]
    finally:
        pages.close()


class Pages:
    """A file mapped read-only, only to ask mincore about it."""

    def __init__(self, path):
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.POINTER(ctypes.c_ubyte)]
        self.libc = libc
        fd = os.open(path, os.O_RDONLY)
        try:
            self.size = os.fstat(fd).st_size
            self.addr = libc.mmap(None, self.size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        finally:
            os.close(fd)
        if self.addr in (None, ctypes.c_void_p(-1).value):
            self.addr = None
            raise OSError(ctypes.get_errno(), "mmap failed")

    def resident(self, offset=0, length=None):
        """Bytes of the range that are in RAM now (whole pages)."""
        if length is None:
            length = self.size - offset
        start = offset - offset % mmap.PAGESIZE
        n = max(0, min(offset + length, self.size) - start)
        if not n:
            return 0
        vec = (ctypes.c_ubyte * ((n + mmap.PAGESIZE - 1) // mmap.PAGESIZE))()
        if self.libc.mincore(self.addr + start, n, vec):
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        data = bytes(vec)
        pages = len(data) - data.translate(bytes(i & 1 for i in range(256))).count(0)
        return min(n, pages * mmap.PAGESIZE)

    def close(self):
        if self.addr is not None:
            self.libc.munmap(self.addr, self.size)
            self.addr = None
