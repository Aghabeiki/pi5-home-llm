"""The kernels and the thread pool.

kernels_ref.c is built for this machine and compared with plain Python. The
assembly runs in an emulator (kcheck: one call, the whole memory comes back) and
is compared with kernels_ref.c: integers exactly, floats closely. Nothing may
be written outside the outputs, and preserved registers must stay.
Tools from the environment: CROSS, QEMU, CC_ARM, PATH, CC.
Only right results are checked; speeds in an emulator mean nothing.
"""
import ctypes
import json
import math
import os
import random
import shutil
import struct
import subprocess
import tempfile
import unittest

# The ARM tools come from the environment: CROSS is the prefix of as and ld (for
# example aarch64-linux-gnu-), QEMU the emulator, CC_ARM the cross compiler with
# its flags (else CROSS + gcc). PATH and the like must fit them.
CROSS = os.environ.get('CROSS')
QEMU = os.environ.get('QEMU')
AS = (CROSS or '') + 'as'
LD = (CROSS or '') + 'ld'
CC = os.environ.get('CC', 'gcc')
CC_ARM = os.environ.get('CC_ARM', (CROSS or '') + 'gcc').split()
ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'small_moe', 'engine')
ENV = dict(os.environ)


def no_arm(*also):
    """Why the ARM tests cannot run here, or None."""
    if CROSS is None or not QEMU:
        return 'ARM tests need CROSS and QEMU in the environment'
    missing = [p for p in (QEMU,) + also if not shutil.which(p)]
    return 'ARM tests need: ' + ', '.join(missing) if missing else None

(Q4_GEMV, Q3_GEMV, Q4_GEMM4, QUANT_ROWS, QUANT_VEC, Q4_GEMM, Q8_ROWS, RMS, SCALE_MUL,
 GELU_MUL, ATTN, SOFTMAX, ADD_VALUES, ROPE, ADD, SKETCH, TURN, BEST, HEADS,
 QUANT_FIXED, N4_GEMM, N2_GEMM, FIXED_OUT, FIXED_ROUND, N2_ROWS,
 MIX_HEADS, MIX_ROUND, TOP_OF, Q8_GEMM, BLOCK_SUMS, OFFSETS_ADD, F32_ROWS, KDA_STEP,
 EXP_MUL, SILU_MUL, SIGMOID, CONV_SILU, L2_NORM, ROPE_PAIRS, FIX_ADD, FIX_OUT,
 REPACK_Q4) = range(42)
SKETCH_PLACES = (384, 640)


def run(command, **kw):
    done = subprocess.run(command, capture_output=True, text=True, env=ENV, **kw)
    if done.returncode:
        raise AssertionError(' '.join(command) + '\n' + done.stdout + done.stderr)
    return done


def f32(values):
    return struct.pack('<%df' % len(values), *values)


def f16(values):
    return struct.pack('<%de' % len(values), *values)


def i8(values):
    return struct.pack('<%db' % len(values), *values)


class Memory:
    """A memory image: buffers with random bytes between them."""

    def __init__(self, rng):
        self.rng, self.data = rng, bytearray()

    def add(self, content, unit=4):
        """content: bytes or a size (random bytes). Returns a pointer argument."""
        if isinstance(content, int):
            content = self.rng.randbytes(content)
        gap = 32 + unit * self.rng.randrange(8)          # also odd alignments
        gap += -(len(self.data) + gap) % unit
        self.data += self.rng.randbytes(gap)
        at = Pointer(len(self.data))
        self.data += content
        return at

    def done(self):
        self.data += self.rng.randbytes(64)
        return bytes(self.data)


class Pointer(int):
    pass


class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        why = no_arm(AS, LD, 'make', CC)
        if why:
            raise unittest.SkipTest(why)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        # a copy, built the way the Dockerfile does it: nothing is left in the repository
        build = os.path.join(cls.tmp.name, 'engine')
        shutil.copytree(ENGINE, build, ignore=shutil.ignore_patterns('*.o', 'pibench', 'kcheck', 'sme'))
        made = subprocess.run(['make', '-C', build, 'AS=' + AS, 'LD=' + LD, 'pibench', 'kcheck'],
                              env=ENV, capture_output=True, text=True)
        said = (made.stdout + made.stderr).replace('--fatal-warnings', '').lower()
        if made.returncode or 'warning' in said or 'circular' in said:
            raise AssertionError('build failed or warned:\n' + made.stdout + made.stderr)
        cls.build = build
        so = os.path.join(cls.tmp.name, 'ref.so')
        run([CC, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC', '-o', so,
             os.path.join(build, 'kernels_ref.c'), '-lm'])
        lib = ctypes.CDLL(so)
        p, i, l, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_long, ctypes.c_float
        signatures = {
            QUANT_ROWS: ('k_quant_rows', [p, i, i, p, p], None),
            QUANT_VEC: ('k_quant_vec', [p, i, p], f),
            Q4_GEMM: ('k_q4_gemm', [i, p, p, p, p, i, p, l], None),
            Q8_ROWS: ('k_q8_rows', [i, i, p, p, p, f, p], None),
            RMS: ('k_rms', [p, i], f),
            SCALE_MUL: ('k_scale_mul', [p, p, p, f, i], None),
            GELU_MUL: ('k_gelu_mul', [p, p, p, i], None),
            ATTN: ('k_attn_scores', [p, i, p, l, i, i, p], None),
            SOFTMAX: ('k_softmax', [p, i], None),
            ADD_VALUES: ('k_add_values', [p, p, l, p, i, i], None),
            ROPE: ('k_rope', [p, p, p, i], None),
            ADD: ('k_add', [p, p, i], None),
            SKETCH: ('k_sketch', [i, p, i, p, p, i], None),
            TURN: ('k_turn', [p, p, p, i], None),
            BEST: ('k_best', [p, i, i, p], i),
            HEADS: ('k_add_heads', [p, l, i, p, l, p, i, i], None),
            QUANT_FIXED: ('k_quant_fixed', [p, i, i, f, p, p], None),
            N4_GEMM: ('k_n4_gemm', [i, p, p, i, p, l], None),
            N2_GEMM: ('k_n2_gemm', [i, p, p, i, p, l], None),
            FIXED_OUT: ('k_fixed_out', [p, i, p, f, p, i], None),
            FIXED_ROUND: ('k_fixed_round', [p, i, f], None),
            N2_ROWS: ('k_n2_rows', [i, l, p, p, i, p], None),
            MIX_HEADS: ('k_mix_heads', [p, l, i, p, l, p, p, i, i], None),
            MIX_ROUND: ('k_mix_round', [p, f, i, p], f),
            TOP_OF: ('k_top_of', [p, i], f),
            Q8_GEMM: ('k_q8_gemm', [i, p, p, p, p, i, p, l], None),
            BLOCK_SUMS: ('k_block_sums', [p, p, i, i, p], None),
            OFFSETS_ADD: ('k_offsets_add', [i, p, p, i, p], None),
            F32_ROWS: ('k_f32_rows', [i, i, p, p, p], None),
            KDA_STEP: ('k_kda_step', [p, p, p, p, p, f, f, p], None),
            EXP_MUL: ('k_exp_mul', [p, p, f, i], None),
            SILU_MUL: ('k_silu_mul', [p, p, p, i], None),
            SIGMOID: ('k_sigmoid', [p, p, i], None),
            CONV_SILU: ('k_conv_silu', [p, p, p, p, p, p, i], None),
            L2_NORM: ('k_l2_norm', [p, p, f, i], None),
            ROPE_PAIRS: ('k_rope_pairs', [p, p, p, i], None),
            FIX_ADD: ('k_fix_add', [p, p, f, i], None),
            FIX_OUT: ('k_fix_out', [p, p, p, i], None),
            REPACK_Q4: ('k_repack_q4', [p, p, i, i, i], None),
        }
        cls.ref = {}
        for number, (name, args, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes, function.restype = args, result
            cls.ref[number] = function

    def emulate(self, name, args=(), data=b'', cpu='cortex-a76'):
        return subprocess.run([QEMU, '-cpu', cpu, os.path.join(self.build, name), *args],
                              input=data, env=ENV, capture_output=True, timeout=50)

    def arm(self, kernel, args, image, s0=0.0, s1=0.0):
        mask, values = 0, [0] * 9
        for n, a in enumerate(args):
            if isinstance(a, Pointer):
                mask |= 1 << n
            values[n] = a % (1 << 64)               # negative ints too
        job = struct.pack('<2I8QffQ40x', kernel, mask, *values[:8], s0, s1, values[8]) + image
        done = self.emulate('kcheck', data=job)
        self.assertEqual(done.returncode, 0, 'kcheck failed, kernel %d' % kernel)
        self.assertEqual(len(done.stdout), 4 + len(image))
        return struct.unpack_from('<f', done.stdout)[0], done.stdout[4:]

    def plain_c(self, kernel, args, image, s0=None):
        room = ctypes.create_string_buffer(len(image) + 64)
        base = (ctypes.addressof(room) + 63) & ~63
        ctypes.memmove(base, image, len(image))
        call = [base + a if isinstance(a, Pointer) else a for a in args]
        if s0 is not None:                  # the float arguments' place in C
            floats = s0 if isinstance(s0, tuple) else (s0,)
            at = {Q8_ROWS: 5, SCALE_MUL: 3, QUANT_FIXED: 3, FIXED_OUT: 3, FIXED_ROUND: 2,
                  MIX_ROUND: 1, KDA_STEP: 5, EXP_MUL: 2, L2_NORM: 2, FIX_ADD: 2}[kernel]
            call[at:at] = floats
        result = self.ref[kernel](*call)
        return result, ctypes.string_at(base, len(image))

    def both(self, kernel, args, image, outputs=(), s0=None, what=''):
        """outputs: (pointer, count, absolute floor per value) of float results."""
        floats = s0 if isinstance(s0, tuple) else (0.0 if s0 is None else s0,)
        r_arm, m_arm = self.arm(kernel, args, image, *floats)
        r_c, m_c = self.plain_c(kernel, args, image, s0)
        rest_arm, rest_c = bytearray(m_arm), bytearray(m_c)
        for at, count, rel, floor in outputs:
            got = struct.unpack_from('<%df' % count, m_arm, at)
            want = struct.unpack_from('<%df' % count, m_c, at)
            for n, (g, w) in enumerate(zip(got, want)):
                low = floor[n] if isinstance(floor, list) else floor
                self.assertLessEqual(abs(g - w), rel * abs(w) + low,
                                     '%s kernel %d value %d: %r != %r' % (what, kernel, n, g, w))
            rest_arm[at:at + 4 * count] = rest_c[at:at + 4 * count] = bytes(4 * count)
        self.assertTrue(rest_arm == rest_c, '%s kernel %d: other bytes differ, first at %d' % (
            what, kernel, next((i for i, (a, b) in enumerate(zip(rest_arm, rest_c)) if a != b), -1)))
        return r_arm, r_c, m_arm, m_c

    # ---- the matrix kernels, against plain Python as well ----

    def matrix_case(self, rng, nblk, nin, extreme=None):
        def value():
            if extreme:
                return extreme[1]
            return rng.choice((-128, 127)) if rng.random() < 0.1 else rng.randint(-128, 127)

        m = Memory(rng)
        w, sw, a, sa = bytearray(), [], [], []
        expect, size = [0.0] * (4 * nin), [0.0] * (4 * nin)
        for _ in range(nblk):
            block = [[extreme[0] if extreme else rng.randint(-8, 7) for _ in range(32)]
                     for _ in range(4)]
            w += pack_q4(block)
            scales = [half(1.0 if extreme else rng.uniform(0.01, 2.0)) for _ in range(4)]
            sw += scales
            for j in range(nin):
                x = [value() for _ in range(32)]
                s = single(1.0 if extreme else rng.uniform(0.001, 0.05))
                a += x
                sa.append(s)
                for row in range(4):
                    term = scales[row] * s * sum(p * q for p, q in zip(block[row], x))
                    expect[4 * j + row] += term
                    size[4 * j + row] += abs(term)
        args = [nblk, m.add(bytes(w)), m.add(f16(sw), 2), m.add(i8(a), 1), m.add(f32(sa))]
        out = m.add(16 * nin)
        return m, args, out, expect, size

    def test_q4_gemm(self):
        rng = random.Random(5)
        for nin in (1, 2, 3, 4):
            cases = [(n, None) for n in (0, 1, 2, 3, 8, 48, 97)]
            cases += [(33, (w, a)) for w in (-8, 7) for a in (-128, 127)]
            for nblk, extreme in cases:
                m, args, out, expect, size = self.matrix_case(rng, nblk, nin, extreme)
                call = args + [nin, out, rng.choice((0, 256, 2048))]
                floor = [1e-6 * s for s in size]
                *_, m_c = self.both(Q4_GEMM, call, m.done(), [(out, 4 * nin, 1e-5, floor)],
                                    what='nin %d, %d blocks' % (nin, nblk))
                for g, e, s in zip(struct.unpack_from('<%df' % (4 * nin), m_c, out), expect, size):
                    self.assertLessEqual(abs(g - e), 1e-5 * abs(e) + 1e-6 * s, 'C reference')

    def test_old_matrix_kernels(self):
        """q4_gemv, q3_gemv, q4_gemm4 of kernels.s (pibench uses q3_gemv)."""
        rng = random.Random(6)
        for nblk in (1, 2, 3, 40, 96):
            for kernel, nin in ((Q4_GEMV, 1), (Q4_GEMM4, 4)):
                m, args, out, expect, size = self.matrix_case(rng, nblk, nin)
                image = m.done()
                _, got = self.arm(kernel, args + [out, 256], image)
                self.close(got, out, expect, size)
            levels = [-128, 127, -1, 0, 1, 64, -64, 5]
            m = Memory(rng)
            block = [[[rng.randrange(8) for _ in range(32)] for _ in range(4)] for _ in range(nblk)]
            x = [[rng.randint(-128, 127) for _ in range(32)] for _ in range(nblk)]
            args = [nblk, m.add(b''.join(pack_q3(b) for b in block)),
                    m.add(f16([1.0] * 4 * nblk), 2), m.add(i8(sum(x, [])), 1),
                    m.add(f32([0.5] * nblk))]
            out = m.add(16)
            args += [out, m.add(i8(levels), 1), 256]
            _, got = self.arm(Q3_GEMV, args, m.done())
            terms = [[0.5 * sum(levels[i] * v for i, v in zip(block[b][r], x[b]))
                      for b in range(nblk)] for r in range(4)]
            self.close(got, out, [sum(t) for t in terms], [sum(map(abs, t)) for t in terms])

    def close(self, image, at, expect, size):
        for g, e, s in zip(struct.unpack_from('<%df' % len(expect), image, at), expect, size):
            self.assertLessEqual(abs(g - e), 1e-5 * abs(e) + 1e-6 * s)

    def test_every_single_weight(self):
        """One non-zero weight at a time finds any mix-up in the layout."""
        rng = random.Random(8)
        for row, col in ((r, c) for r in range(4) for c in range(32)):
            block = [[0] * 32 for _ in range(4)]
            block[row][col] = 5
            x = [0] * 64
            x[col] = 3
            x[32 + col] = -2
            m = Memory(rng)
            args = [1, m.add(pack_q4(block)), m.add(f16([1.0] * 4), 2), m.add(i8(x), 1),
                    m.add(f32([1.0, 1.0]))]
            out = m.add(32)
            _, got = self.arm(Q4_GEMM, args + [2, out, 0], m.done())
            expect = [v if r == row else 0.0 for v in (15.0, -10.0) for r in range(4)]
            self.assertEqual(list(struct.unpack_from('<8f', got, out)), expect, (row, col))

    # ---- quantizing ----

    def floats(self, rng, n, kind):
        if kind == 'zero':
            return [0.0] * n
        if kind == 'ties':                   # halves after scaling by 127/127
            return [single(rng.randint(-126, 126) + 0.5) for _ in range(n - 1)] + [127.0] * min(n, 1)
        size = 10 ** rng.uniform(-6, 4)
        return [single(rng.gauss(0, size)) for _ in range(n)]

    def test_quant_rows(self):
        rng = random.Random(11)
        for nin in (1, 2, 3, 4):
            for cols in (32, 64, 256, 1536):
                m = Memory(rng)
                x = []
                for j in range(nin):
                    for b in range(cols // 32):
                        kind = rng.choice(('plain', 'plain', 'zero', 'ties'))
                        x += self.floats(rng, 32, kind)
                args = [m.add(f32(x)), nin, cols, m.add(cols * nin, 1), m.add(cols // 8 * nin)]
                *_, got = self.both(QUANT_ROWS, args, m.done())
                first = struct.unpack_from('<32b', got, args[3])
                top = max(map(abs, x[:32]))
                for value, q in zip(x[:32], first):
                    self.assertLessEqual(abs(q * top / 127 - value), top / 254 * 1.001)

    def test_quant_vec(self):
        rng = random.Random(12)
        for n in (0, 1, 7, 15, 16, 17, 31, 64, 255, 256, 1536):
            for kind in ('plain', 'zero', 'ties'):
                m = Memory(rng)
                args = [m.add(f32(self.floats(rng, n, kind))), n, m.add(n, 1)]
                r_arm, r_c, *_ = self.both(QUANT_VEC, args, m.done())
                self.assertEqual(r_arm, r_c, (n, kind))

    # ---- output list and vectors ----

    def test_q8_rows(self):
        rng = random.Random(13)
        for nrows in (0, 1, 2, 3, 4, 5, 11, 64):
            for cols in (16, 32, 48, 256, 1536):
                m = Memory(rng)
                sa = single(rng.uniform(0.001, 0.05))
                args = [nrows, cols, m.add(nrows * cols, 1),
                        m.add(f32([rng.uniform(0.001, 0.1) for _ in range(nrows)])),
                        m.add(cols, 1), m.add(4 * nrows)]
                out = args[5]
                # integers exactly, and the two multiplications round as in C
                self.both(Q8_ROWS, args, m.done(), [(out, nrows, 0.0, 0.0)], s0=sa,
                          what='%d x %d' % (nrows, cols))

    def test_vectors(self):
        rng = random.Random(14)
        for n in (0, 1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 100, 1536, 6144):
            gauss = lambda: f32([single(rng.gauss(0, 3)) for _ in range(n)])
            m = Memory(rng)
            x = m.add(gauss())
            r_arm, r_c, *_ = self.both(RMS, [x, n], m.done())
            self.assertLessEqual(abs(r_arm - r_c), 1e-5 * r_c, n)

            m = Memory(rng)
            y, x, w = m.add(4 * n), m.add(gauss()), m.add(gauss())
            image, s = m.done(), single(rng.uniform(0.1, 4))
            self.both(SCALE_MUL, [y, x, w, n], image, [(y, n, 0.0, 0.0)], s0=s)
            self.both(SCALE_MUL, [x, x, w, n], image, [(x, n, 0.0, 0.0)], s0=s)

            m = Memory(rng)
            y, x = m.add(gauss()), m.add(gauss())
            self.both(ADD, [y, x, n], m.done(), [(y, n, 0.0, 0.0)])

    def test_gelu_mul(self):
        rng = random.Random(15)
        special = [0.0, -0.0, 1e-30, -1e-30, 1.0, -1.0, -3.0, -4.0, -6.0, -10.0, -30.0,
                   -1e4, 10.0, 30.0, 1e4]
        for n in (1, 2, 3, 4, 7, 4096, len(special)):
            gate = special if n == len(special) else [single(rng.uniform(-9, 9)) for _ in range(n)]
            up = [single(rng.gauss(0, 2)) for _ in range(n)]
            m = Memory(rng)
            args = [m.add(4 * n), m.add(f32(gate)), m.add(f32(up)), n]
            y = args[0]
            # C loses digits for very negative gates (1 + tanh): a small floor
            floor = [2e-7 * abs(g * u) + 1e-30 for g, u in zip(gate, up)]
            image = m.done()
            *_, got, _ = self.both(GELU_MUL, args, image, [(y, n, 2e-5, floor)])
            for g, u, value in zip(gate, up, struct.unpack_from('<%df' % n, got, y)):
                z = math.sqrt(2 / math.pi) * g * (1 + 0.044715 * g * g)
                exact = g * u / (1 + math.exp(min(-2 * z, 700)))
                self.assertLessEqual(abs(value - exact), 2e-5 * abs(exact) + 1e-30, (g, u))
            for at in (args[1], args[2]):   # in place
                call = [at, args[1], args[2], n]
                self.both(GELU_MUL, call, image, [(at, n, 2e-5, floor)])

    def test_softmax(self):
        rng = random.Random(16)
        for n in (1, 2, 3, 15, 16, 17, 100, 4097, 32768):
            for kind in ('plain', 'wide', 'masked'):
                x = [single(rng.uniform(-5, 5) if kind == 'plain' else rng.uniform(-300, 300))
                     for _ in range(n)]
                if kind == 'masked':
                    x = [float('-inf') if rng.random() < 0.5 else v for v in x]
                    x[rng.randrange(n)] = 0.0
                m = Memory(rng)
                at = m.add(f32(x))
                *_, got, _ = self.both(SOFTMAX, [at, n], m.done(), [(at, n, 1e-4, 1e-30)],
                                       what='%s %d' % (kind, n))
                self.assertAlmostEqual(sum(struct.unpack_from('<%df' % n, got, at)), 1, 4)

    def test_attn_scores(self):
        rng = random.Random(17)
        for d in (16, 32, 48, 64, 256):
            for nq in (0, 1, 2, 3, 4, 5, 9):
                nkeys = rng.choice((0, 1, 2, 3, 4, 5, 7, 8, 13, 40))
                for nkeys in {nkeys, 6}:
                    stride = d + rng.choice((0, 0, 8, 100))
                    m = Memory(rng)
                    args = [m.add(nq * d, 1), nq, m.add(nkeys * stride, 1), stride, nkeys, d,
                            m.add(4 * nq * nkeys)]
                    self.both(ATTN, args, m.done(), what='d %d nq %d keys %d' % (d, nq, nkeys))
        m = Memory(rng)                     # the largest sums
        args = [m.add(i8([-128] * 4096), 1), 4, m.add(i8([-128] * 5120), 1), 1024, 5, 1024,
                m.add(80)]
        *_, got, _ = self.both(ATTN, args, m.done())
        self.assertEqual(struct.unpack_from('<20i', got, args[6]), (1024 * 16384,) * 20)

    def test_add_values(self):
        rng = random.Random(18)
        for d in (16, 48, 64, 80, 256):
            for n in (0, 1, 2, 3, 17, 200):
                stride = d + rng.choice((0, 0, 16, 7))
                weight = [single(rng.uniform(0, 0.02)) for _ in range(n)]
                m = Memory(rng)
                args = [m.add(f32([single(rng.gauss(0, 1)) for _ in range(d)])),
                        m.add(n * stride, 1), stride, m.add(f32(weight)), n, d]
                image = m.done()
                floor = 1e-5 * (1 + 64 * sum(weight))
                self.both(ADD_VALUES, args, image, [(args[0], d, 1e-5, floor)],
                          what='d %d n %d' % (d, n))

    def test_add_heads(self):
        rng = random.Random(28)
        for d in (16, 48, 64, 256, 512):
            for nh in (1, 2, 3, 4):
                for n in (0, 1, 2, 17, 64):
                    stride = d + rng.choice((0, d, 16, 7))
                    ystride = d + rng.choice((0, 0, 5, 64))
                    weight = [single(rng.uniform(0, 0.02)) for _ in range(4 * n)]
                    m = Memory(rng)
                    y = f32([single(rng.gauss(0, 1)) for _ in range((nh - 1) * ystride + d)])
                    args = [m.add(y), ystride, nh, m.add(n * stride, 1), stride, m.add(f32(weight)),
                            n, d]
                    image = m.done()
                    floor = 1e-5 * (1 + 64 * sum(weight) / 4)
                    out = [(args[0] + 4 * h * ystride, d, 1e-5, floor) for h in range(nh)]
                    self.both(HEADS, args, image, out, what='d %d n %d heads %d' % (d, n, nh))

    def test_mix_heads(self):
        rng = random.Random(29)
        cases = [(d, nh, n, None) for d in (16, 48, 64, 256, 512) for nh in (1, 2, 3, 4)
                 for n in (0, 4, 8, 20, 64)]
        # the largest weights and values, and no weights at all
        cases += [(32, 4, 1024, (127, -128)), (32, 4, 64, (127, 127)), (32, 3, 64, (0, -128))]
        for d, nh, n, extreme in cases:
            stride = d + rng.choice((0, d, 16, 7))
            ystride = d + rng.choice((0, 0, 5, 64))
            m = Memory(rng)
            y = [single(rng.gauss(0, 1)) for _ in range((nh - 1) * ystride + d)]
            v = [extreme[1] if extreme else rng.randint(-128, 127) for _ in range(n * stride)]
            w = [extreme[0] if extreme else rng.choice((0, 127, rng.randint(0, 127),
                                                        rng.randint(-128, 127)))
                 for _ in range(4 * n)]
            scale = [single(rng.uniform(0, 0.02)) for _ in range(nh)]
            args = [m.add(f32(y)), ystride, nh, m.add(i8(v), 1), stride, m.add(i8(w), 1),
                    m.add(f32(scale)), n, d]
            what = 'd %d n %d heads %d' % (d, n, nh)
            *_, got, _ = self.both(MIX_HEADS, args, m.done(), what=what)       # the same bits
            for h in range(nh):
                j = rng.randrange(d)
                total = sum(w[4 * h + i % 4 + 16 * (i // 4)] * v[i * stride + j] for i in range(n))
                value = struct.unpack_from('<f', got, args[0] + 4 * (h * ystride + j))[0]
                self.assertAlmostEqual(value, y[h * ystride + j] + scale[h] * total,
                                       delta=1e-5 * (1 + abs(scale[h] * total)), msg=what)

    def test_mix_round_and_top(self):
        rng = random.Random(30)
        for n in (0, 4, 8, 12, 16, 20, 32, 64, 256):
            for kind in ('plain', 'zero', 'tiny', 'one', 'ties'):
                for mul in (1.0, single(1.0 / 254.0)):
                    g = [single(rng.random() ** 8) for _ in range(n)]
                    if kind in ('zero', 'tiny'):
                        g = [0.0 if kind == 'zero' else single(1e-35) for _ in range(n)]
                    if kind == 'one' and n:
                        g = [0.0] * n
                        g[rng.randrange(n)] = single(3e-27)
                    if kind == 'ties':          # halves round to even
                        g = [single(rng.randrange(254) / 2) for _ in range(n)]
                        if n:
                            g[0] = 127.0
                    m = Memory(rng)
                    args = [m.add(f32(g)), n, m.add(4 * n, 1)]
                    r_arm, r_c, got, _ = self.both(MIX_ROUND, args, m.done(), s0=mul,
                                                   what='n %d %s' % (n, kind))
                    self.assertEqual(r_arm, r_c, (n, kind))
                    q = struct.unpack_from('<%db' % (4 * n), got, args[2])
                    mine = [q[16 * (i // 4) + i % 4] for i in range(n)]
                    top = max([x * mul for x in g], default=0)
                    if top >= 1e-30:
                        for x, value in zip(g, mine):
                            self.assertLessEqual(abs(value - x * mul / top * 127), 0.51)
                    else:
                        self.assertEqual((r_arm, mine), (0.0, [0] * n))
        for n in (0, 1, 3, 4, 15, 16, 17, 31, 32, 33, 64, 200):
            for at in {0, n // 2, n - 1} if n else {0}:
                x = [single(rng.random()) for _ in range(n)]
                if n:
                    x[at] = 2.0
                m = Memory(rng)
                args = [m.add(f32(x)), n]
                r_arm, r_c, *_ = self.both(TOP_OF, args, m.done(), what='n %d' % n)
                self.assertEqual((r_arm, r_c), (max(x, default=0.0),) * 2)

    def test_rope(self):
        rng = random.Random(19)
        for d in (0, 8, 64, 256):
            angle = [rng.uniform(-math.pi, math.pi) for _ in range(d // 2)]
            x = [single(rng.gauss(0, 2)) for _ in range(d)]
            m = Memory(rng)
            args = [m.add(f32(x)), m.add(f32([math.cos(a) for a in angle])),
                    m.add(f32([math.sin(a) for a in angle])), d]
            floor = [1e-6 * (abs(x[i % (d // 2)]) + abs(x[i % (d // 2) + d // 2]))
                     for i in range(d)]
            *_, got, _ = self.both(ROPE, args, m.done(), [(args[0], d, 1e-5, floor)])
            if d:
                first = struct.unpack_from('<f', got, args[0])[0]
                self.assertAlmostEqual(first, x[0] * math.cos(angle[0])
                                       - x[d // 2] * math.sin(angle[0]), 4)

    # ---- the model with experts: the same bits as the C code ----

    def some(self, rng, n, size=1.0):
        return f32([single(rng.gauss(0, size)) for _ in range(n)])

    def test_q8_gemm(self):
        rng = random.Random(40)
        for nin in (1, 2, 3, 4):
            # 48: the model's matrices; 8, 16, 144: the other widths
            for nblk, extreme in [(n, None) for n in (0, 1, 2, 5, 8, 16, 48, 96)] + [
                    (48, (-128, -128)), (48, (127, -128)), (3, (127, 127))]:
                value = lambda i: extreme[i] if extreme else rng.choice(
                    (-128, 127, rng.randint(-128, 127), rng.randint(-20, 20)))
                w = [value(0) for _ in range(128 * nblk)]
                sw = [half(rng.choice((0.0, 1.0, rng.uniform(1e-5, 2.0)))) for _ in range(4 * nblk)]
                a = [value(1) for _ in range(32 * nblk * nin)]
                sa = [single(rng.choice((0.0, rng.uniform(1e-4, 0.1)))) for _ in range(nblk * nin)]
                m = Memory(rng)
                args = [nblk, m.add(i8(w), 1), m.add(f16(sw), 2), m.add(i8(a), 1), m.add(f32(sa)),
                        nin, m.add(16 * nin), rng.choice((0, 1024, 4096))]
                *_, got, _ = self.both(Q8_GEMM, args, m.done(), what='nin %d, %d' % (nin, nblk))
                out = struct.unpack_from('<%df' % (4 * nin), got, args[6])
                j, row = rng.randrange(nin), rng.randrange(4)
                terms = [sw[4 * b + row] * sa[b * nin + j]
                         * sum(w[128 * b + 16 * (c // 4) + 4 * row + c % 4]
                               * a[32 * (b * nin + j) + c] for c in range(32)) for b in range(nblk)]
                self.assertAlmostEqual(out[4 * j + row], sum(terms),
                                       delta=1e-5 * sum(map(abs, terms)) + 1e-30)

    def test_block_sums_and_offsets(self):
        rng = random.Random(41)
        for nin in (1, 2, 3, 4):
            for nblk in (0, 1, 2, 3, 5, 16, 48, 97):
                a = [rng.choice((-128, 127, rng.randint(-128, 127))) for _ in range(32 * nblk * nin)]
                if nblk == 3:
                    a = [-128] * len(a)
                m = Memory(rng)
                args = [m.add(i8(a), 1), m.add(self.some(rng, nblk * nin, 0.01)), nblk, nin,
                        m.add(4 * nblk * nin)]
                self.both(BLOCK_SUMS, args, m.done(), what='%d x %d' % (nblk, nin))
                m = Memory(rng)
                off = [half(rng.gauss(0, 1)) for _ in range(4 * nblk)]
                args = [nblk, m.add(f16(off), 2), m.add(self.some(rng, nblk * nin, 3)), nin,
                        m.add(self.some(rng, 4 * nin))]
                self.both(OFFSETS_ADD, args, m.done(), what='%d x %d' % (nblk, nin))

    def test_f32_rows(self):
        rng = random.Random(42)
        for nrows in (0, 1, 2, 3, 4, 5, 7, 16, 128, 130):
            for cols in (0, 8, 16, 64, 1536):
                if nrows * cols > 200000:
                    continue
                m = Memory(rng)
                args = [nrows, cols, m.add(self.some(rng, nrows * cols)),
                        m.add(self.some(rng, cols)), m.add(4 * nrows)]
                self.both(F32_ROWS, args, m.done(), what='%d x %d' % (nrows, cols))

    def test_kda_step(self):
        rng = random.Random(43)
        for kind in ('plain', 'large', 'fresh', 'tiny'):
            size = {'plain': 0.1, 'large': 100.0, 'fresh': 0.0, 'tiny': 1e-20}[kind]
            m = Memory(rng)
            state = self.some(rng, 128 * 128, size)
            keep = f32([single(rng.choice((0.0, 1.0, rng.random()))) for _ in range(128)])
            args = [m.add(state), m.add(keep), m.add(self.some(rng, 128, 0.1)),
                    m.add(self.some(rng, 128)), m.add(self.some(rng, 128, 0.1)), m.add(512)]
            floats = (single(rng.uniform(0, 1)), single(1 / math.sqrt(128)))
            image = m.done()
            *_, got, _ = self.both(KDA_STEP, args, image, s0=floats, what=kind)
            self.assertNotEqual(got[args[0]:args[0] + 65536], image[args[0]:args[0] + 65536])

    def exp_values(self, rng, n):
        special = [0.0, -0.0, 1.0, -1.0, 87.0, 87.9, 88.0, 88.1, -86.9, -87.0, -87.1, 1e4, -1e4,
                   float('inf'), float('-inf'), 1e-40, 0.34657359, -0.34657359]
        x = [single(rng.choice((rng.uniform(-90, 90), rng.uniform(-10, 10), rng.gauss(0, 1))))
             for _ in range(n)]
        for i, v in zip(range(n), special):
            x[i] = single(v)
        return x

    def test_exp_silu_sigmoid(self):
        rng = random.Random(44)
        for n in (0, 1, 2, 3, 4, 5, 15, 16, 17, 31, 35, 128, 512, 2048, 6144):
            x = self.exp_values(rng, n)
            m = Memory(rng)
            y, at = m.add(4 * n), m.add(f32(x))
            mul = single(rng.uniform(-2, 2))
            image = m.done()
            *_, got, _ = self.both(EXP_MUL, [y, at, n], image, s0=mul, what='exp %d' % n)
            for v, value in zip(x, struct.unpack_from('<%df' % n, got, y)):
                z = single(max(-87.0, min(88.0, v * mul if v * mul == v * mul else 0.0)))
                if abs(v) < 1e30:
                    self.assertLessEqual(abs(value / math.exp(z) - 1), 1e-6, z)
            self.both(EXP_MUL, [at, at, n], image, s0=mul, what='exp in place %d' % n)

            m = Memory(rng)
            y, at = m.add(4 * n), m.add(f32(x))
            image = m.done()
            *_, got, _ = self.both(SIGMOID, [y, at, n], image, what='sigmoid %d' % n)
            for v, value in zip(x, struct.unpack_from('<%df' % n, got, y)):
                if -80 < v < 80:
                    exact = 1 / (1 + math.exp(-v))
                    self.assertLessEqual(abs(value - exact), 1e-6 * exact, v)
            self.both(SIGMOID, [at, at, n], image, what='sigmoid in place %d' % n)

            m = Memory(rng)
            y, gate = m.add(4 * n), m.add(f32([v if abs(v) < 1e30 else 1.0 for v in x]))
            up = m.add(self.some(rng, n, 3))
            image = m.done()
            for out in (y, gate, up):
                self.both(SILU_MUL, [out, gate, up, n], image, what='silu %d' % n)

    def test_conv_silu(self):
        rng = random.Random(45)
        for n in (0, 4, 8, 12, 64, 128, 132):
            m = Memory(rng)
            args = [m.add(4 * n)] + [m.add(self.some(rng, n, rng.choice((0.1, 3, 40))))
                                     for _ in range(4)] + [m.add(self.some(rng, 4 * n)), n]
            self.both(CONV_SILU, args, m.done(), what='n %d' % n)

    def test_l2_norm_and_rope_pairs(self):
        rng = random.Random(46)
        eps = single(1e-6)
        for d in (0, 8, 16, 64, 128, 256, 1536):
            for size in (1.0, 0.0, 1e-25, 1e10):
                m = Memory(rng)
                y, x = m.add(4 * d), m.add(self.some(rng, d, size))
                image = m.done()
                self.both(L2_NORM, [y, x, d], image, s0=eps, what='%d %g' % (d, size))
                self.both(L2_NORM, [x, x, d], image, s0=eps, what='in place %d' % d)
        for d in (0, 2, 4, 6, 8, 10, 16, 62, 64, 66, 256):
            angle = [rng.uniform(-math.pi, math.pi) for _ in range(d // 2)]
            m = Memory(rng)
            args = [m.add(self.some(rng, d, 2)), m.add(f32([math.cos(a) for a in angle])),
                    m.add(f32([math.sin(a) for a in angle])), d]
            self.both(ROPE_PAIRS, args, m.done(), what='d %d' % d)

    def test_fix_add_and_out(self):
        rng = random.Random(47)
        for n in (0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 1536, 1537):
            values = [single(rng.choice((rng.gauss(0, 1), rng.gauss(0, 1000), 2.0 ** -34,
                                         -2.0 ** -34, 3 * 2.0 ** -34, 0.0, -0.0))) for _ in range(n)]
            acc = [rng.choice((0, 1, -1, rng.randint(-2 ** 50, 2 ** 50))) for _ in range(n)]
            for weight in (1.0, 2.0, single(rng.uniform(0, 1.5)), single(-0.3)):
                m = Memory(rng)
                args = [m.add(struct.pack('<%dq' % n, *acc), 8), m.add(f32(values)), n]
                *_, got, _ = self.both(FIX_ADD, args, m.done(), s0=weight, what='n %d' % n)
                for a, v, new_ in zip(acc, values, struct.unpack_from('<%dq' % n, got, args[0])):
                    self.assertEqual(new_, a + round(v * weight * 2.0 ** 32))
            big = [rng.choice((v, rng.randint(-2 ** 62, 2 ** 62), 2 ** 55 + 1)) for v in acc]
            m = Memory(rng)
            args = [m.add(f32(values)), m.add(struct.pack('<%dq' % n, *big), 8),
                    m.add(self.some(rng, n)), n]
            self.both(FIX_OUT, args, m.done(), what='n %d' % n)

    def test_repack_q4(self):
        rng = random.Random(48)
        for rows, nblk, step in ((0, 1, 18), (4, 1, 18), (4, 1, 20), (8, 3, 18), (8, 3, 20),
                                 (16, 16, 18), (512, 48, 18), (512, 48, 20), (1536, 16, 18)):
            src = rng.randbytes(rows * nblk * step)
            m = Memory(rng)
            # the source may stand anywhere
            args = [m.add(rows // 4 * nblk * 72), m.add(src, rng.choice((1, 2, 4))),
                    rows, nblk, step]
            *_, got, _ = self.both(REPACK_Q4, args, m.done(), what='%d %d %d' % (rows, nblk, step))
            if rows:
                g, b, r, c = (rng.randrange(rows // 4), rng.randrange(nblk), rng.randrange(4),
                              rng.randrange(16))
                q = src[step * ((4 * g + r) * nblk + b):][:step]
                out = got[args[0] + g * nblk * 72:][:nblk * 72]
                self.assertEqual(out[64 * b + 16 * (c // 4) + 4 * r + c % 4], q[step - 16 + c] ^ 0x88)
                self.assertEqual(out[64 * nblk + 8 * b + 2 * r:][:2], q[:2])

    # ---- the sketch of the output list ----

    def sketch(self, rng, ngroup, nh, places, fill=None):
        """fill: None (random), or (nibble byte of all words, entry of all tables)."""
        m = Memory(rng)
        most = entry_limit(places)
        size = places * 16                      # of one group, and of one table
        if fill is None:
            bits = rng.randbytes(ngroup * size)
            # random entries, with 0 and the largest one more often
            values = list(range(most + 1)) + [0, most] * 8
            tab = bytes(rng.choices(values, k=nh * size))
        else:
            bits, tab = bytes([fill[0]]) * (ngroup * size), bytes([fill[1]]) * (nh * size)
        args = [ngroup, m.add(bits, 1), nh, m.add(tab, 1), m.add(nh * ngroup * 64, 2), places]
        *_, got = self.both(SKETCH, args, m.done(),
                            what='%d places, %d groups, nh %d' % (places, ngroup, nh))
        sums = struct.unpack_from('<%dH' % (nh * ngroup * 32), got, args[4])
        return bits, tab, sums

    def test_sketch(self):
        rng = random.Random(31)
        for places in SKETCH_PLACES:
            for nh in (1, 2, 3, 4, 5):
                for ngroup in (0, 1, 3, 7):
                    bits, tab, sums = self.sketch(rng, ngroup, nh, places)
                    if not ngroup:
                        continue
                    for _ in range(20):         # the C reference against the layout
                        h, g, w = rng.randrange(nh), rng.randrange(ngroup), rng.randrange(32)
                        total = 0
                        for j in range(places):
                            byte = bits[(g * places + j) * 16 + w % 16]
                            total += tab[(h * places + j) * 16
                                         + (byte >> 4 if w >= 16 else byte & 15)]
                        self.assertEqual(sums[(h * ngroup + g) * 32 + w], total)

    def test_sketch_largest(self):
        rng = random.Random(32)
        self.assertEqual([entry_limit(p) for p in SKETCH_PLACES], [127, 102])
        for places, most, total in ((384, 127, 48768), (640, 102, 65280)):
            for nh in (1, 2, 3, 4, 5):
                for ngroup in (0, 1, 3):
                    for nibbles in (0x00, 0xff, 0x5a):
                        *_, sums = self.sketch(rng, ngroup, nh, places, fill=(nibbles, most))
                        self.assertEqual(set(sums), {total} if ngroup else set())

    def test_turn(self):
        rng = random.Random(33)
        for parts in (3, 5):
            width = 512 * parts
            for case in range(12):
                x = [single(rng.gauss(0, 10 ** rng.uniform(-3, 3))) for _ in range(width)]
                if case < 3:                    # one value only: every output is used
                    x = [0.0] * width
                    x[rng.randrange(width)] = 1.0
                one = [rng.choice((-1.0, 1.0)) for _ in range(width)]
                two = [rng.choice((-1.0, 1.0)) for _ in range(width)]
                m = Memory(rng)
                args = [m.add(f32(x)), m.add(f32(one)), m.add(f32(two)), parts]
                *_, got, want = self.both(TURN, args, m.done(), what='turn, %d parts' % parts)
                self.assertEqual(got, want)     # to the last bit
                y = struct.unpack_from('<%df' % width, got, args[0])
                before, after = math.fsum(v * v for v in x), math.fsum(v * v for v in y)
                self.assertLessEqual(abs(math.sqrt(after) - math.sqrt(before)),
                                     1e-6 * math.sqrt(before))
                if case in (0, 3):              # against the matrix itself
                    exact = turn(x, one, two)
                    close = 1e-6 * math.sqrt(before)
                    for v, w in zip(y, exact):
                        self.assertLessEqual(abs(v - w), close)

    def test_best(self):
        rng = random.Random(34)
        for n in (0, 1, 5, 15, 16, 17, 31, 32, 100, 1000, 5000):
            for kind in ('plain', 'ties', 'same', 'rising', 'falling'):
                for k in {0, 1, 2, 3, 10, 256, n, n + 3}:
                    if k > 300 and n > 1000:
                        continue
                    x = [single(rng.gauss(0, 5)) for _ in range(n)]
                    if kind == 'ties':
                        x = [float(rng.randrange(4)) for _ in range(n)]
                    if kind == 'same':
                        x = [2.5] * n
                    if kind in ('rising', 'falling'):
                        x.sort(reverse=kind == 'falling')
                    m = Memory(rng)
                    args = [m.add(f32(x)), n, k, m.add(4 * max(0, min(n, k)))]
                    r_arm, r_c, got, _ = self.both(BEST, args, m.done(),
                                                   what='%s n %d k %d' % (kind, n, k))
                    count = max(0, min(n, k))
                    self.assertEqual(struct.unpack('<i', struct.pack('<f', r_arm))[0], count)
                    self.assertEqual(r_c, count)
                    idx = struct.unpack_from('<%di' % count, got, args[3])
                    self.assertEqual(len(set(idx)), count)
                    self.assertEqual(sorted((x[i] for i in idx), reverse=True),
                                     sorted(x, reverse=True)[:count])

    # ---- matrices with fixed ranges ----

    def test_quant_fixed(self):
        rng = random.Random(41)
        huge = [float('inf'), float('-inf'), float('nan'), 1e38, -1e38, 3e9, -3e9, 2.0 ** 31,
                127.0, 127.5, 128.0, -127.5, -128.0, -128.5, -129.0, 126.5, 0.5, -0.5, 1.5,
                -1.5, 2.5, -0.0, 32767.6, -32769.0, 65536.0]
        for nin in (1, 2, 3, 4):
            for cols in (0, 64, 128, 256, 1536):
                for kind in ('plain', 'ties', 'huge', 'zero'):
                    si = single(rng.choice((1.0, 0.5)) if kind in ('ties', 'huge')
                                else rng.uniform(0.001, 0.3))
                    n = nin * cols
                    if kind == 'plain':
                        x = [single(rng.gauss(0, 60 * si)) for _ in range(n)]
                    elif kind == 'ties':
                        x = [single((rng.randint(-140, 140) + 0.5) * si) for _ in range(n)]
                    elif kind == 'huge':
                        x = [rng.choice(huge) for _ in range(n)]
                    else:
                        x = [rng.choice((0.0, -0.0)) for _ in range(n)]
                    m = Memory(rng)
                    args = [m.add(f32(x)), nin, cols, m.add(n, 1), m.add(4 * nin)]
                    *_, got = self.both(QUANT_FIXED, args, m.done(), s0=si,
                                        what='%s nin %d cols %d' % (kind, nin, cols))
                    a = struct.unpack_from('<%db' % n, got, args[3])
                    sums = struct.unpack_from('<%di' % nin, got, args[4])
                    for j in range(nin):
                        want = [fixed(single(v / si)) for v in x[j * cols:(j + 1) * cols]]
                        have = [a[64 * ((c // 64) * nin + j) + c % 64] for c in range(cols)]
                        self.assertEqual(have, want, (kind, nin, cols, j))
                        self.assertEqual(sums[j], sum(want))

    def gemm_case(self, rng, bits, nblk, nin, weight=None, value=None):
        """Both kinds of block matrix; returns the C result, checked against the assembly."""
        low, high = -(1 << bits - 1), (1 << bits - 1) - 1
        kernel, pack, size = ((N4_GEMM, pack_n4, 128) if bits == 4 else (N2_GEMM, pack_n2, 64))
        w, a, expect = bytearray(), [], [0] * (4 * nin)
        for _ in range(nblk):
            block = [[rng.randint(low, high) if weight is None else weight for _ in range(64)]
                     for _ in range(4)]
            packed = pack(block)
            self.assertEqual(len(packed), size)
            w += packed
            for j in range(nin):
                x = [rng.choice((-128, 127, 0, rng.randint(-128, 127))) if value is None
                     else value for _ in range(64)]
                a += x
                for row in range(4):
                    expect[4 * j + row] += sum((v - low) * q for v, q in zip(block[row], x))
        m = Memory(rng)
        args = [nblk, m.add(bytes(w), 1), m.add(i8(a), 1), nin, m.add(16 * nin),
                rng.choice((0, 256, 2048))]
        *_, got, _ = self.both(kernel, args, m.done(),
                               what='%d bits nin %d, %d blocks' % (bits, nin, nblk))
        self.assertEqual(list(struct.unpack_from('<%di' % (4 * nin), got, args[4])), expect)

    def test_fixed_gemm(self):
        """n4 and n2: assembly = C = plain Python."""
        rng = random.Random(42)
        for bits in (4, 2):
            low, high = -(1 << bits - 1), (1 << bits - 1) - 1
            for nin in (1, 2, 3, 4):
                for nblk in (0, 1, 2, 3, 8, 24, 97):
                    self.gemm_case(rng, bits, nblk, nin)
                for weight in (low, high, 0):
                    for value in (-128, 127, 0):
                        self.gemm_case(rng, bits, 33, nin, weight, value)

    def test_fixed_every_single_weight(self):
        """One weight that differs from the rest finds any mix-up in the layouts."""
        rng = random.Random(43)
        for bits, kernel, pack in ((4, N4_GEMM, pack_n4), (2, N2_GEMM, pack_n2)):
            low = -(1 << bits - 1)
            for row, col in ((r, c) for r in range(4) for c in range(64)):
                block = [[low] * 64 for _ in range(4)]      # n = 0
                block[row][col] = low + 3
                x = [0] * 128
                x[col], x[64 + col] = 5, -7
                m = Memory(rng)
                args = [1, m.add(pack(block), 1), m.add(i8(x), 1), 2, m.add(32), 0]
                run_it = self.arm if (row + col) % 5 == 0 else self.plain_c
                _, got = run_it(kernel, args, m.done())
                expect = [v if r == row else 0 for v in (15, -21) for r in range(4)]
                self.assertEqual(list(struct.unpack_from('<8i', got, args[4])), expect,
                                 (bits, row, col))

    def test_fixed_out_and_round(self):
        rng = random.Random(44)
        for n in (0, 1, 3, 7, 8, 9, 16, 31, 256, 1536):
            for kind in ('plain', 'ties', 'huge'):
                off = rng.randint(-100000, 100000)
                acc = [off + rng.randint(-300, 300) for _ in range(n)]
                f = [single(rng.uniform(0.001, 2.0)) for _ in range(n)]
                so = single(rng.uniform(0.001, 0.5))
                if kind == 'ties':
                    acc = [off + 2 * rng.randint(-140, 140) + 1 for _ in range(n)]
                    f = [0.5] * n
                if kind == 'huge':
                    acc = [rng.choice((off + 2 ** 30, off - 2 ** 30, off, off - 1, off + 1))
                           for _ in range(n)]
                    f = [rng.choice((1e38, -1e38, 1e-38, 3e9, float('inf'), 1.0, -0.0))
                         for _ in range(n)]
                m = Memory(rng)
                args = [m.add(struct.pack('<%di' % n, *acc)), off, m.add(f32(f)), m.add(4 * n), n]
                *_, got, want = self.both(FIXED_OUT, args, m.done(), s0=so, what=(kind, n))
                self.assertEqual(got, want)
                for a, b, y in zip(acc, f, struct.unpack_from('<%df' % n, got, args[3])):
                    product = single(a - off) * b               # inf * 0 is NaN
                    if abs(product) < 1e30:                     # else: clamped anyway
                        product = single(product)
                    self.assertEqual(struct.pack('<f', y), f32([single(fixed(product) * so)]))

                if kind == 'huge':
                    y = [rng.choice((float('inf'), float('-inf'), float('nan'), 1e38, -1e38,
                                     -0.0, 127.5 * so, -128.5 * so)) for _ in range(n)]
                elif kind == 'ties':
                    so = 0.25
                    y = [(rng.randint(-140, 140) + 0.5) * so for _ in range(n)]
                else:
                    y = [single(rng.gauss(0, 60 * so)) for _ in range(n)]
                m = Memory(rng)
                args = [m.add(f32(y)), n]
                *_, got, want = self.both(FIXED_ROUND, args, m.done(), s0=so, what=(kind, n))
                self.assertEqual(got, want)
                for v, r in zip(y, struct.unpack_from('<%df' % n, got, args[0])):
                    part = v / so
                    if abs(part) < 1e30:
                        part = single(part)
                    exact = single(fixed(part) * so)
                    self.assertEqual(struct.pack('<f', r), f32([exact]))

    def test_n2_rows(self):
        rng = random.Random(45)
        for nrows in (0, 1, 2, 3, 4, 5, 7, 8, 11, 33):
            for cols in (0, 64, 128, 256, 1536):
                for weight, value in ((None, None), (-2, -128), (1, -128), (1, 127)):
                    if weight is not None and (cols != 1536 or nrows != 5):
                        continue
                    rows = [[rng.randint(-2, 1) if weight is None else weight for _ in range(cols)]
                            for _ in range(nrows)]
                    a = [rng.randint(-128, 127) if value is None else value for _ in range(cols)]
                    stride = cols // 4 + rng.choice((0, 0, 1, 24))
                    w = bytearray(rng.randbytes(nrows * stride))
                    for r, row in enumerate(rows):
                        w[r * stride:r * stride + cols // 4] = pack_n2_row(row)
                    m = Memory(rng)
                    args = [nrows, stride, m.add(bytes(w), 1), m.add(i8(a), 1), cols,
                            m.add(4 * nrows)]
                    *_, got, _ = self.both(N2_ROWS, args, m.done(),
                                           what='%d x %d' % (nrows, cols))
                    self.assertEqual(list(struct.unpack_from('<%di' % nrows, got, args[5])),
                                     [sum((v + 2) * q for v, q in zip(row, a)) for row in rows])

    # ---- programs ----

    def test_programs_are_static(self):
        for name in ('kcheck', 'pibench'):
            with open(os.path.join(self.build, name), 'rb') as f:
                elf = f.read()
            table, = struct.unpack_from('<Q', elf, 32)
            entry, count = struct.unpack_from('<2H', elf, 54)
            kinds = [struct.unpack_from('<I', elf, table + i * entry)[0] for i in range(count)]
            self.assertNotIn(2, kinds, name)    # PT_DYNAMIC
            self.assertNotIn(3, kinds, name)    # PT_INTERP

    def test_pibench_quick(self):
        done = self.emulate('pibench', ['quick'])
        self.assertEqual(done.returncode, 0, done.stdout)
        lines = [json.loads(line) for line in done.stdout.decode().splitlines()]
        kinds = [(x['test'], x.get('threads'), x.get('kb'), x.get('bytes')) for x in lines]
        expected = [(t, n, None, None) for t in ('ram_read', 'write_q4', 'write_q3') for n in (1, 2, 3, 4)]
        expected += [('tile_q4', n, kb, None) for kb in (32, 64, 96, 128, 160, 224, 320, 448, 640)
                     for n in (1, 4)]
        expected += [('prefetch', None, None, b) for b in (0, 256, 512, 1024, 2048)]
        expected += [('gemm_nin', 4, None, None)] * 4 + [('sketch', 4, None, None)] * 2
        self.assertEqual(kinds, expected)
        self.assertEqual([x['nin'] for x in lines if x['test'] == 'gemm_nin'], [1, 2, 3, 4])
        self.assertEqual([x['nh'] for x in lines if x['test'] == 'sketch'], [1, 3])
        for x in lines:
            for key in ('gbs', 'gmacs', 'mwords'):
                if key in x:
                    self.assertGreater(x[key], 0, x)

    def test_pibench_refuses_old_processor(self):
        done = self.emulate('pibench', ['quick'], cpu='cortex-a53')
        self.assertEqual(done.returncode, 2)
        self.assertIn('error', json.loads(done.stdout))


def half(x):
    return struct.unpack('<e', struct.pack('<e', x))[0]


def single(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def positions():
    """(group, half, byte, row, column) of every weight of a block."""
    for k in range(4):
        for h in range(2):
            for i in range(16):
                yield k, h, i, i // 4, 16 * h + 4 * k + i % 4


def pack_q4(block):
    """block[row][column] in -8..7 -> 64 bytes."""
    out = bytearray(64)
    for k, h, i, row, col in positions():
        out[16 * k + i] |= (block[row][col] & 15) << (4 * h)
    return bytes(out)


def pack_q3(block):
    """block[row][column] = index 0..7 -> 48 bytes (P0, P1, H)."""
    out = bytearray(48)
    third_bit = ((2, 3, 0, 1), (6, 7, 4, 5))   # where in H, per group k
    for k, h, i, row, col in positions():
        index = block[row][col]
        out[16 * (k // 2) + i] |= (index & 3) << (2 * (k % 2) + 4 * h)
        out[32 + i] |= (index >> 2) << third_bit[h][k]
    return bytes(out)


def pack_n4(block):
    """block[row][column] in -8..7, 4 x 64 -> 128 bytes."""
    return b''.join(pack_nibbles([row[h:h + 32] for row in block]) for h in (0, 32))


def pack_nibbles(block):
    """A half block: 4 x 32 weights, unsigned nibbles n = weight + 8."""
    out = bytearray(64)
    for k, h, i, row, col in positions():
        out[16 * k + i] |= (block[row][col] + 8) << (4 * h)
    return bytes(out)


def pack_n2(block):
    """block[row][column] in -2..1, 4 x 64 -> 64 bytes."""
    out = bytearray(64)
    for g in range(4):
        for i in range(16):
            for b in range(4):
                out[16 * g + i] |= (block[i // 4][16 * b + 4 * g + i % 4] + 2) << (2 * b)
    return bytes(out)


def pack_n2_row(row):
    """A row of the output list: weights -2..1, a multiple of 64 of them."""
    out = bytearray(len(row) // 4)
    for c in range(len(row) // 64):
        for i in range(16):
            for b in range(4):
                out[16 * c + i] |= (row[64 * c + 16 * b + i] + 2) << (2 * b)
    return bytes(out)


def fixed(v):
    """clamp(rint(v)) to int8, a NaN gives 0."""
    if v != v:
        return 0
    return round(max(-128.0, min(127.0, v)))


def entry_limit(places):
    """K_ENTRY(places) of kernels.h."""
    return 127 if places <= 512 else 65535 // places


def turn(x, one, two):
    """k_turn written with the matrix itself."""
    parts = len(x) // 512
    def h(v):
        used = [(c, v[c]) for c in range(512) if v[c]]
        return [math.fsum(-a if bin(r & c).count('1') % 2 else a for c, a in used)
                for r in range(512)]

    x = [v * s for v, s in zip(x, one)]
    x = [v for p in range(parts) for v in h(x[512 * p:512 * p + 512])]
    y = [x[512 * p + i] * two[parts * i + p] for i in range(512) for p in range(parts)]
    return [v / 512 for p in range(parts) for v in h(y[512 * p:512 * p + 512])]


# ---- the thread pool and the half precision helpers, in C ----

# Very many short pool_run_any jobs: every piece runs exactly once, every id at
# most once, nothing runs after the job has returned. Random delays (also inside
# pool.c, with -DPOOL_STRESS) make workers late. Arguments: jobs, threads.
ANY_TEST = r'''
#define _GNU_SOURCE
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pool.h"

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "line %d, job %ld\n", __LINE__, current); abort(); } } while (0)

typedef struct {
    long number;
    int pieces;
    atomic_int next, ran[64];
    int out[50];                // plain memory: the pool must order it
    int seen_by[64];
    atomic_int taking;          // threads inside fn at this moment
    int max;                    // the limit of this job
} Job;

static long current;            // only for messages
static atomic_long live;        // number of the job that may run, 0: none
static atomic_long late, joined;

void pool_stress_delay(void)
{
    static _Thread_local unsigned state;
    if (!state)
        state = (unsigned)(size_t)&state | 1;
    state ^= state << 13, state ^= state >> 17, state ^= state << 5;
    if (state % 4096 == 0) {                    // long: the others move on
        struct timespec t = { 0, 1000 + state / 4096 % 150000 };
        nanosleep(&t, NULL);
    } else if (state % 16 == 0) {
        for (volatile unsigned i = 0; i < state / 16 % 2000; i++)
            ;
    }
}

static void piece_run(void *arg, int id, int n)
{
    Job *j = arg;
    long number = j->number;
    CHECK(id >= 0 && id < n && n == pool_size());
    CHECK(atomic_load(&live) == number);        // the job is still on
    CHECK(!atomic_exchange(&j->ran[id], 1));
    // not counted down: at most "max" take part in the whole job
    int inside = atomic_fetch_add(&j->taking, 1) + 1;
    CHECK(inside <= (j->max < 1 ? 1 : j->max));
    if (id)
        atomic_fetch_add_explicit(&joined, 1, memory_order_relaxed);
    int i;
    while ((i = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < j->pieces) {
        j->out[i]++;
        j->seen_by[id]++;
        pool_stress_delay();
    }
    CHECK(atomic_load(&live) == number);        // and was not closed under us
    // not counted down: at most "max" may take part in all
}

static void everybody(void *arg, int id, int n)
{
    (void)n;
    ((int *)arg)[id]++;
}

int main(int argc, char **argv)
{
    long jobs = argc > 1 ? atol(argv[1]) : 100000;
    int threads = argc > 2 ? atoi(argv[2]) : 4;
    CHECK(pool_start(threads) == threads);
    pool_count(1);
    unsigned r = 12345;
    for (current = 1; current <= jobs; current++) {
        r = r * 1103515245u + 12345u;
        Job j;                  // on the stack, like the engine's
        memset(&j, 0, sizeof j);
        j.number = current;
        j.pieces = 1 + (int)(r >> 16) % 50;
        // every limit: 1, 2, 3 and all
        j.max = r % 5 == 0 ? threads : 1 + (int)(r >> 8) % 4;
        atomic_store(&live, current);
        pool_run_any(piece_run, &j, j.max);
        atomic_store(&live, 0);
        int done = 0;
        for (int i = 0; i < 50; i++)
            CHECK(j.out[i] == (i < j.pieces));
        for (int i = 0; i < threads; i++)
            done += j.seen_by[i];
        CHECK(done == j.pieces);
        for (int i = 1; i < threads; i++)
            if (!atomic_load(&j.ran[i]))
                atomic_fetch_add_explicit(&late, 1, memory_order_relaxed);
        memset(&j, 0xa5, sizeof j);             // a late reader would see this
        if (r % 1009 == 0) {                    // a job for everybody between
            int hits[64] = { 0 };
            pool_run(everybody, hits);
            for (int i = 0; i < threads; i++)
                CHECK(hits[i] == 1);
        }
        if (r % 509 == 0) {                     // let them fall asleep
            struct timespec t = { 0, 200000 };
            nanosleep(&t, NULL);
        }
        if (current % (jobs / 7 + 1) == 0)      // restart
            CHECK(pool_start(threads) == threads);
    }
    PoolCounts seen;
    pool_counts(&seen);
    CHECK(seen.waits >= 0 && seen.wakes <= 2 * jobs + 100 && !seen.late[0]);
    pool_stop();
    printf("any ok: %ld jobs, %d threads, workers joined %ld, missed %ld\n",
           jobs, threads, atomic_load(&joined), atomic_load(&late));
    return 0;
}
'''

POOL_TEST = r'''
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "pool.h"

static long hits[64], job;          // plain memory: the pool must order it
static void count(void *arg, int id, int n)
{
    if (n != pool_size() || id < 0 || id >= n || *(long *)arg != job)
        abort();
    hits[id]++;
}

static void run_jobs(int threads, long jobs)
{
    int n = pool_start(threads);
    if (n != (threads < 1 ? 1 : threads))
        abort();
    for (int i = 0; i < n; i++)
        hits[i] = 0;
    for (long k = 0; k < jobs; k++) {
        job = k;
        long mine = k;
        pool_run(count, &mine);
        if (k % (jobs / 4 + 1) == 1)
            usleep(2000);           // let the workers fall asleep
    }
    for (int i = 0; i < n; i++)
        if (hits[i] != jobs)
            abort();
}

int main(int argc, char **argv)
{
    long jobs = argc > 1 ? atol(argv[1]) : 100000;
    long zero = 0;
    pool_run(count, &zero);         // without pool_start
    run_jobs(4, jobs);
    run_jobs(1, 100);
    run_jobs(3, jobs / 10);
    run_jobs(2 * (int)sysconf(_SC_NPROCESSORS_ONLN), jobs / 100);  // oversubscribed
    for (int i = 0; i < 100; i++)
        run_jobs(1 + i % 5, 3);     // start and stop
    pool_stop();
    pool_stop();
    puts("pool ok");
    return 0;
}
'''

HALF_TEST = r'''
#include <stdio.h>
#include "kernels.h"
int main(void)
{
    for (uint32_t h = 0; h < 65536; h++) {
        if ((h & 0x7c00) == 0x7c00 && (h & 0x3ff))
            continue;
        if (k_f32_to_f16(k_f16_to_f32((float16)h)) != h)
            return 1;
    }
    float f;
    while (fread(&f, 4, 1, stdin) == 1) {
        float16 h = k_f32_to_f16(f);
        fwrite(&h, 2, 1, stdout);
    }
    return 0;
}
'''


class Helpers(unittest.TestCase):
    def setUp(self):
        if not shutil.which(CC):
            self.skipTest('no C compiler')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def build(self, code, compiler, extra, name):
        source = os.path.join(self.tmp, name + '.c')
        program = os.path.join(self.tmp, name)
        with open(source, 'w') as f:
            f.write(code)
        run([*compiler, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-I', ENGINE, *extra,
             '-o', program, source, *([os.path.join(ENGINE, 'pool.c')] if 'pool.h' in code else []),
             '-pthread'])
        return program

    def test_half_precision(self):
        rng = random.Random(21)
        values = [single(rng.uniform(-1, 1) * 2.0 ** rng.randint(-27, 16)) for _ in range(20000)]
        values = [v for v in values if abs(v) < 65504]
        values += [0.0, -0.0, 65504.0, 2.0 ** -24, 2.0 ** -25, 3 * 2.0 ** -25, 1 + 2.0 ** -11]
        program = self.build(HALF_TEST, [CC], [], 'half')
        done = subprocess.run([program], input=f32(values), capture_output=True, check=True)
        self.assertEqual(done.stdout, f16(values))

    def test_pool(self):
        program = self.build(POOL_TEST, [CC], [], 'pool')
        self.assertIn('pool ok', run([program], timeout=50).stdout)

    def test_pool_run_any(self):
        program = self.build(ANY_TEST, [CC], ['-DPOOL_STRESS'], 'any')
        for threads in ('2', '4', '9'):
            self.assertIn('any ok', run([program, '20000', threads], timeout=50).stdout)

    def test_pool_on_one_core(self):
        if not shutil.which('taskset'):
            self.skipTest('no taskset')
        program = self.build(POOL_TEST, [CC], [], 'pool')
        core = str(min(os.sched_getaffinity(0)))
        self.assertIn('pool ok', run(['taskset', '-c', core, program, '2000'], timeout=50).stdout)

    def test_pool_thread_sanitizer(self):
        # the sanitizer fails at random where addresses are randomized widely
        fixed = ['setarch', os.uname().machine, '-R'] if shutil.which('setarch') else []
        for code, args, name in ((POOL_TEST, ['5000'], 'pool_tsan'),
                                 (ANY_TEST, ['20000', '4'], 'any_tsan')):
            try:
                program = self.build(code, [CC], ['-fsanitize=thread', '-g', '-DPOOL_STRESS']
                                     if code is ANY_TEST else ['-fsanitize=thread', '-g'], name)
                done = subprocess.run([*fixed, program, *args], capture_output=True, text=True,
                                      timeout=50)
            except AssertionError as error:
                self.skipTest('no thread sanitizer: %s' % error)
            if 'unexpected memory mapping' in done.stderr:
                self.skipTest('thread sanitizer does not run here')
            self.assertNotIn('WARNING: ThreadSanitizer', done.stderr)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_pool_on_arm(self):
        why = no_arm(CC_ARM[0])
        if why:
            self.skipTest(why)
        program = self.build(POOL_TEST, CC_ARM, ['-static'], 'pool_arm')
        done = run([QEMU, '-cpu', 'cortex-a76', program, '3000'], timeout=50)
        self.assertIn('pool ok', done.stdout)
        program = self.build(ANY_TEST, CC_ARM, ['-static', '-DPOOL_STRESS'], 'any_arm')
        done = run([QEMU, '-cpu', 'cortex-a76', program, '10000', '4'], timeout=50)
        self.assertIn('any ok', done.stdout)


if __name__ == '__main__':
    unittest.main()
