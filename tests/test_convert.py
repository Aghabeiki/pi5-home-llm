"""Preparing a model: "sme convert" of small made-up sources (small_models.py).

The program is built from the sources with the C kernels, or named by SME. The
app's program is built with musl, whose C library is stricter than glibc: set
SME_MUSL to such a program (with an emulator in front, if it needs one) to run
the converting with it, too.
"""
import glob
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import tempfile
import unittest

import small_models

TESTS = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(os.path.dirname(TESTS), "small_moe", "engine")
CC = os.environ.get("CC", "gcc")
SOURCES = ["model.c", "moe.c", "moe_store.c", "moe_list.c", "convert.c", "convert_phone.c",
           "convert_moe.c", "tokenizer.c", "pool.c", "kernels_ref.c"]


class Sources(unittest.TestCase):
    def test_no_numbered_formats(self):
        # musl's printf refuses a format that names argument 2 and not argument 1
        for path in glob.glob(os.path.join(ENGINE, "*.[ch]")):
            with open(path, encoding="utf-8") as f:
                self.assertEqual(re.findall(r"%\d+\$\w*", f.read()), [], os.path.basename(path))


def built(folder):
    """The program as a command."""
    if os.environ.get("SME"):
        return [os.path.abspath(os.environ["SME"])]
    subprocess.run(["make", "-s", "-C", ENGINE, "sme", "REF=1", "OUT=" + folder], check=True)
    return [os.path.join(folder, "sme")]


@unittest.skipUnless(shutil.which(CC) and shutil.which("make"), "needs a C compiler and make")
class Convert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        cls.programs = {"C build": built(cls.dir)}
        if os.environ.get("SME_MUSL"):
            cls.programs["musl"] = shlex.split(os.environ["SME_MUSL"])
        cls.gemma, cls.helper, cls.phone, cls.ling = (
            os.path.join(cls.dir, name) for name in ("gemma.gguf", "helper.gguf", "phone.safetensors",
                                                     "ling.gguf"))
        small_models.gemma_gguf(cls.gemma)
        small_models.helper_gguf(cls.helper)
        small_models.phone_safetensors(cls.phone)
        small_models.ling_gguf(cls.ling)

    def sme(self, program, *args, **more):
        return subprocess.run(program + list(args), capture_output=True, text=True, timeout=240, **more)

    def check_model(self, source, helper="-"):
        """Every program prepares the source; the result opens and answers."""
        for name, program in self.programs.items():
            with self.subTest(program=name):
                out = os.path.join(self.dir, "out.sme")
                done = self.sme(program, "convert", source, helper, out)
                self.assertEqual(done.returncode, 0, done.stderr)
                info = self.sme(program, "info", out)
                self.assertEqual(info.returncode, 0, info.stderr)
                line = json.dumps({"id": 1, "tokens": [2, 300, 301, 302], "max": 4, "temp": 0})
                run = self.sme(program, "run", out, "-c", "64", input=line + "\n")
                self.assertEqual(run.returncode, 0, run.stderr)
                last = json.loads(run.stdout.splitlines()[-1])
                self.assertTrue(last.get("done") and "error" not in last and last["n"] > 0, run.stdout)
                os.remove(out)

    def test_gemma(self):
        self.check_model(self.gemma, self.helper)

    def test_phone_version(self):
        self.check_model(self.phone, self.helper)

    def test_model_with_experts(self):
        self.check_model(self.ling)


@unittest.skipUnless(shutil.which(CC) and shutil.which("make"), "needs a C compiler and make")
class Damaged(unittest.TestCase):
    """Cut and impossible files end with a message, not with a crash."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        cls.program = built(cls.dir)
        cls.gemma, cls.helper = (os.path.join(cls.dir, n) for n in ("gemma.gguf", "helper.gguf"))
        small_models.gemma_gguf(cls.gemma)
        small_models.helper_gguf(cls.helper)

    def refused(self, why, source=None, helper=None):
        out = os.path.join(self.dir, "out.sme")
        done = subprocess.run(self.program + ["convert", source or self.gemma, helper or self.helper, out],
                              capture_output=True, text=True, timeout=240)
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn(why, done.stderr)
        self.assertFalse(os.path.exists(out))

    def changed(self, path, at=None, value=None, length=None):
        with open(path, "rb") as f:
            data = bytearray(f.read())
        if at is not None:
            data[at:at + len(value)] = value
        other = os.path.join(self.dir, "changed")
        with open(other, "wb") as f:
            f.write(data[:length])
        return other

    def test_cut(self):
        size = os.path.getsize(self.gemma)
        for length in (30, 2000, size // 10, size // 2, size - 100):
            with self.subTest(length=length):
                self.refused("file too short", source=self.changed(self.gemma, length=length))
        self.refused("file too short",
                     helper=self.changed(self.helper, length=os.path.getsize(self.helper) - 100))

    def test_impossible_counts(self):
        for at in (8, 16):          # tensors, keys
            with self.subTest(at=at):
                self.refused("too many entries",
                             source=self.changed(self.gemma, at, struct.pack("<Q", 1 << 40)))

    def test_impossible_shape(self):
        with open(self.gemma, "rb") as f:
            data = f.read()
        name = b"token_embd.weight"
        at = data.index(struct.pack("<Q", len(name)) + name) + 8 + len(name) + 4    # its two sizes
        for sizes in ((1 << 40, 1 << 40), (1536, 0), (1536, 1 << 20)):
            with self.subTest(sizes=sizes):
                self.refused("file too short",
                             source=self.changed(self.gemma, at, struct.pack("<2Q", *sizes)))

    def test_more_tensors_than_the_table_holds(self):
        many = os.path.join(self.dir, "many.gguf")
        small_models.helper_gguf(many, layers=130, d=8)
        self.refused("too many tensors", helper=many)


@unittest.skipUnless(shutil.which(CC) and shutil.which("make"), "needs a C compiler and make")
class SlidingWindow(unittest.TestCase):
    def test_the_oldest_place_a_chat_goes_back_to(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        source, helper, model, edge = (os.path.join(folder, n) for n in ("m.gguf", "h.gguf", "m.sme", "edge"))
        # one sliding layer with two heads: thousands of words take seconds
        small_models.gemma_gguf(source, heads=2, n_ple=256, full=(False,), own=1)
        small_models.helper_gguf(helper)
        subprocess.run(built(folder) + ["convert", source, helper, model], check=True, capture_output=True)
        subprocess.run([CC, "-std=c11", "-O3", "-march=native", "-D_GNU_SOURCE=", "-I", ENGINE, "-o", edge,
                        os.path.join(TESTS, "ring_edge.c"), *SOURCES, "-lm", "-pthread"],
                       cwd=ENGINE, check=True, capture_output=True)
        done = subprocess.run([edge, model], capture_output=True, text=True, timeout=240)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
