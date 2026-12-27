"""Speed of random 448 KB reads from the card."""
import mmap
import os
import random
import shutil
import time

BLOCK = 448 * 1024
TEST_SIZE = 128 << 20
TEMP = "sdtest.tmp"     # in the data folder, without a model file


def measure(data_dir, model_path=None, test_size=TEST_SIZE, reads=200, seconds=8):
    made = None
    path, source = model_path, "model file"
    if not path or not os.path.isfile(path) or os.path.getsize(path) < 4 * BLOCK:
        if shutil.disk_usage(data_dir).free < test_size + 10 ** 9:
            raise RuntimeError("Not enough free space for the card test.")
        path = made = os.path.join(data_dir, TEMP)
        source = "test file"
    try:
        if made:
            with open(made, "wb") as f:
                for _ in range(test_size >> 20):
                    f.write(os.urandom(1 << 20))
                f.flush()
                os.fsync(f.fileno())
        return dict(_read(path, reads, seconds), source=source)
    finally:
        if made and os.path.exists(made):
            os.remove(made)


def _read(path, reads, seconds):
    direct = True
    buf = mmap.mmap(-1, BLOCK)      # page aligned, as O_DIRECT needs
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            os.preadv(fd, [buf], 0)
        except OSError:
            os.close(fd)
            raise
    except OSError:                 # file system without O_DIRECT
        direct = False
        fd = os.open(path, os.O_RDONLY)
    try:
        blocks = os.fstat(fd).st_size // BLOCK
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        if not direct:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        spots = random.sample(range(blocks), min(reads, blocks))
        got = count = 0
        start = time.monotonic()
        for i in spots:
            got += os.preadv(fd, [buf], i * BLOCK)
            count += 1
            if time.monotonic() - start > seconds:
                break
        took = max(time.monotonic() - start, 1e-6)
    finally:
        os.close(fd)
        buf.close()
    return {"test": "sd_read", "kb": BLOCK // 1024, "mbs": round(got / took / 1e6, 1),
            "ms": round(took / count * 1000, 2), "direct": direct}
