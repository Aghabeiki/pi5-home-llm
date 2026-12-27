"""The model with experts.

The new kernels of kernels_ref.c are compared with plain Python. moe_fuzz.c
tests the expert store and the engine on a made-up model (small_ling.c, about
170 MB in a temporary folder), in a random order fixed by MOE_SEED. With MOE_FILE
(a prepared file of the real model) in the environment, moe_main.c is built too
and the engine is checked against itself: the same words give the same bits for any
batch length, number of threads and room for experts, and after mark, rewind,
save and load. Against another implementation it is compared by hand.
"""
import ctypes
import math
import os
import random
import shutil
import struct
import subprocess
import tempfile
import unittest

CC = os.environ.get('CC', 'gcc')
TESTS = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(os.path.dirname(TESTS), 'small_moe', 'engine')
MODEL = os.environ.get('MOE_FILE')
SOURCES = ['moe.c', 'moe_store.c', 'moe_list.c', 'convert_moe.c', 'convert.c', 'convert_phone.c',
           'model.c', 'tokenizer.c', 'pool.c', 'kernels_ref.c']
CFLAGS = ['-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-D_GNU_SOURCE=',
          '-march=native', '-I', ENGINE]


def build(out, sources, extra=()):
    done = subprocess.run([CC, *CFLAGS, *extra, '-o', out, *sources, '-lm', '-pthread'],
                          capture_output=True, text=True, cwd=ENGINE)
    if done.returncode:
        raise AssertionError(done.stderr)


def floats(values):
    return (ctypes.c_float * len(values))(*values)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


class Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        lib = os.path.join(cls.dir, 'k.so')
        build(lib, ['kernels_ref.c'], ['-shared', '-fPIC'])
        cls.k = ctypes.CDLL(lib)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def close(self, a, b, tol=1e-5):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertLessEqual(abs(x - y), tol * (1 + abs(y)))

    def test_q8_gemm(self):
        r = random.Random(1)
        for nblk in (1, 3, 48):
            for nin in (1, 2, 3, 4):
                w = [[r.randrange(-128, 128) for _ in range(32 * nblk)] for _ in range(4)]
                sw = [[r.choice((0.5, 0.25, 0.0, 2.0)) for _ in range(4)] for _ in range(nblk)]
                a = [[[r.randrange(-127, 128) for _ in range(32)] for _ in range(nin)]
                     for _ in range(nblk)]
                sa = [[r.choice((1.0, 0.125)) for _ in range(nin)] for _ in range(nblk)]
                packed = [w[row][32 * b + 4 * g + c] for b in range(nblk) for g in range(8)
                          for row in range(4) for c in range(4)]
                half = [struct.unpack('<H', struct.pack('<e', s))[0] for b in sw for s in b]
                out = floats([0] * (4 * nin))
                self.k.k_q8_gemm(
                    nblk, (ctypes.c_int8 * len(packed))(*packed),
                    (ctypes.c_uint16 * len(half))(*half),
                    (ctypes.c_int8 * (32 * nin * nblk))(*[v for b in a for j in b for v in j]),
                    floats([s for b in sa for s in b]), nin, out, ctypes.c_long(0))
                want = [sum(sw[b][row] * sa[b][j] * sum(w[row][32 * b + c] * a[b][j][c]
                                                        for c in range(32))
                            for b in range(nblk)) for j in range(nin) for row in range(4)]
                self.close(list(out), want)

    def test_offsets(self):
        a = [1] * 32 + [2] * 32 + [-3] * 32 + [4] * 32          # 2 blocks, 2 inputs
        sa = [0.5, 1.0, 2.0, 0.25]
        total = floats([0] * 4)
        self.k.k_block_sums((ctypes.c_int8 * 128)(*a), floats(sa), 2, 2, total)
        self.close(list(total), [16, 64, -192, 32])
        half = [struct.unpack('<H', struct.pack('<e', v))[0] for v in (1, 2, 3, 4, 5, 6, 7, 8)]
        out = floats([1] * 8)
        self.k.k_offsets_add(2, (ctypes.c_uint16 * 8)(*half), total, 2, out)
        want = [1 + (row + 1) * total[j] + (row + 5) * total[2 + j]
                for j in range(2) for row in range(4)]
        self.close(list(out), want)

    def test_f32_rows_norm_sigmoid_silu(self):
        r = random.Random(2)
        w = [f32(r.uniform(-1, 1)) for _ in range(3 * 64)]
        x = [f32(r.uniform(-1, 1)) for _ in range(64)]
        y = floats([0] * 3)
        self.k.k_f32_rows(3, 64, floats(w), floats(x), y)
        self.close(list(y), [sum(w[64 * i + c] * x[c] for c in range(64)) for i in range(3)])
        out = floats([0] * 64)
        self.k.k_l2_norm(out, floats(x), ctypes.c_float(1e-6), 64)
        length = math.sqrt(sum(v * v for v in x) + 1e-6)
        self.close(list(out), [v / length for v in x])
        self.k.k_sigmoid(out, floats(x), 64)
        self.close(list(out), [1 / (1 + math.exp(-v)) for v in x])
        self.k.k_silu_mul(out, floats(x), floats(w[:64]), 64)
        self.close(list(out), [v / (1 + math.exp(-v)) * u for v, u in zip(x, w)])

    def test_kda_step(self):
        r = random.Random(3)
        def some(n, low=-1.0, high=1.0):
            return [f32(r.uniform(low, high)) for _ in range(n)]
        m, keep, k, v, q = some(128 * 128, -.1, .1), some(128, 0, 1), some(128, -.1, .1), \
            some(128), some(128, -.1, .1)
        state, out = floats(m), floats([0] * 128)
        self.k.k_kda_step(state, floats(keep), floats(k), floats(v), floats(q),
                          ctypes.c_float(0.5), ctypes.c_float(0.25), out)
        for j in (0, 1, 63, 127):
            row = [m[128 * j + i] * keep[i] for i in range(128)]
            d = (v[j] - sum(a * b for a, b in zip(row, k))) * 0.5
            row = [a + b * d for a, b in zip(row, k)]
            self.close(list(state[128 * j:128 * j + 128]), row)
            self.close([out[j]], [sum(a * b for a, b in zip(row, q)) * 0.25])

    def test_rope_pairs_and_fix_add(self):
        x = floats([1, 2, 3, 4])
        self.k.k_rope_pairs(x, floats([0, 1]), floats([1, 0]), 4)
        self.close(list(x), [-2, 1, 3, 4])
        acc = (ctypes.c_int64 * 3)(1, 0, -1)
        self.k.k_fix_add(acc, floats([1.0, -0.5, 2.0 ** -34]), ctypes.c_float(2.0), 3)
        self.assertEqual(list(acc), [1 + 2 ** 33, -2 ** 32, -1])


class SmallModel(unittest.TestCase):
    def test_store_and_engine(self):
        seed = os.environ.get('MOE_SEED', '1')
        with tempfile.TemporaryDirectory() as folder:
            fuzz = os.path.join(folder, 'moe_fuzz')
            build(fuzz, [os.path.join(TESTS, 'moe_fuzz.c'), os.path.join(TESTS, 'small_ling.c'),
                         *SOURCES], ['-O3', '-Wno-error', '-march=native'])
            done = subprocess.run([fuzz, folder, seed], capture_output=True, text=True,
                                  timeout=240)
            self.assertEqual(done.returncode, 0, f'MOE_SEED={seed}\n{done.stdout}{done.stderr}')


@unittest.skipUnless(MODEL, 'set MOE_FILE to a prepared file to test the engine with it')
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.main = os.path.join(cls.dir, 'moe_main')
        build(cls.main, [os.path.join(TESTS, 'moe_main.c'), *SOURCES], ['-O3', '-Wno-error'])
        r = random.Random(4)
        cls.words = os.path.join(cls.dir, 'words.bin')
        with open(cls.words, 'wb') as f:
            f.write(struct.pack('<80i', *[r.randrange(150000) for _ in range(80)]))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def states(self, *options, words=None, n=80):
        out = os.path.join(self.dir, 'states')
        done = subprocess.run([self.main, 'run', MODEL, words or self.words, '-states', out,
                               *options],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        with open(out, 'rb') as f:
            data = f.read()
        self.assertEqual(len(data), n * 1536 * 4)
        return data

    def test_same_bits(self):
        base = self.states()
        for options in (('-batch', '1'), ('-batch', '7', '-threads', '1'), ('-batch', '2048'),
                        ('-slots', '64'), ('-slots', '64', '-batch', '2048', '-loaders', '1'),
                        ('-slots', '64', '-batch', '3', '-loaders', '8')):
            with self.subTest(options=options):
                self.assertEqual(self.states(*options), base)

    def test_same_bits_long(self):
        # more earlier words than one piece of the attention (192): words that walk
        # through them together (-batch 64), and threads that share one word
        r = random.Random(5)
        words = os.path.join(self.dir, 'long.bin')
        with open(words, 'wb') as f:
            f.write(struct.pack('<450i', *[r.randrange(150000) for _ in range(450)]))

        def run(*options):
            return self.states(*options, words=words, n=450)
        base = run('-batch', '64')
        for options in (('-batch', '5'), ('-batch', '24', '-tile', '16'),
                        ('-batch', '300', '-threads', '1', '-tile', '4096')):
            with self.subTest(options=options):
                self.assertEqual(run(*options), base)

    def test_mark_rewind_save_load(self):
        for options in (('-batch', '7'), ('-slots', '64')):
            done = subprocess.run([self.main, 'state', MODEL, self.words, *options],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == '__main__':
    unittest.main()
