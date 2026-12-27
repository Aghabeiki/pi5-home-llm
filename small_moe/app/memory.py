"""Memory rules.

level() and Policy decide when the engine gives its weight pages back. They do
no input or output. Pages asks which part of a file is in RAM.
"""
import ctypes
import mmap
import os

GB = 10 ** 9
DANGER = 3 * GB // 10        # below this room new requests wait
PSI_LIMIT = 5.0              # percent, "some avg10"

# The memory for the experts of a model that has them, in MB.
STEP = 50                    # it changes in whole steps
MARGIN = 100 * 10 ** 6       # taken away besides what is missing
MORE = 300 * 10 ** 6         # this much above the reserve before it grows again
CALM = 60                    # seconds it has to be that way
SPARE = 150 * 10 ** 6        # kept above the reserve
SETTLE = 6                   # seconds for the engine to act before it shrinks again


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

    def start(self, key, mb):
        """A new model or new settings: begin with mb."""
        self.key, self.mb = key, mb
        self.ample, self.shrunk = None, None

    def tick(self, now, free, reserve, ceiling, least, grow=True):
        """free: bytes free without giving experts back. ceiling: the most, in MB."""
        if free < reserve:
            self.ample = None
            if self.shrunk is None or now - self.shrunk >= SETTLE:
                less = max(steps(least, True), steps(self.mb - (reserve - free + MARGIN) / 10 ** 6))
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
