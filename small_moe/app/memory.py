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
