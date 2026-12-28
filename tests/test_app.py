"""Memory rules, download, chat text, word lists, the engine (a fake one) and the web servers."""
import errno
import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time
import unittest
from collections import namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "small_moe", "app"))
sys.dont_write_bytecode = True

import answers  # noqa: E402
import catalog  # noqa: E402
import chat  # noqa: E402
import chat_ling  # noqa: E402
import cost  # noqa: E402
import coretest  # noqa: E402
import debuglog  # noqa: E402
import download  # noqa: E402
import engine  # noqa: E402
import keeper  # noqa: E402
import memory  # noqa: E402
import model  # noqa: E402
import sdtest  # noqa: E402
import server  # noqa: E402
import settings  # noqa: E402
import state  # noqa: E402
import tools  # noqa: E402
import wordlist  # noqa: E402
import wordlists  # noqa: E402

FAKE = os.path.join(HERE, "fake_sme.py")
MB, GB = 10 ** 6, 10 ** 9


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.policy = memory.Policy(idle_minutes=10, reserve=700 * MB)

    def tick(self, room=1 * GB, psi=0.0, idle=0, busy=False, given=False):
        return self.policy.tick(room, psi, idle, busy, given)

    def test_quiet_after_idle_once(self):
        self.assertEqual(self.tick(idle=599), ("working", False))
        self.assertEqual(self.tick(idle=600), ("quiet", True))
        self.assertEqual(self.tick(idle=700, given=True), ("quiet", False))
        self.assertEqual(self.tick(idle=5, given=True), ("quiet", False))

    def test_idle_with_much_room_keeps_the_model(self):
        self.assertEqual(self.tick(room=2 * GB, idle=3600), ("working", False))
        self.assertEqual(self.tick(room=1400 * MB, idle=600), ("working", False))
        self.assertEqual(self.tick(room=1399 * MB, idle=600), ("quiet", True))

    def test_given_back_stays_quiet_when_room_grows(self):
        self.assertEqual(self.tick(room=4 * GB, idle=700, given=True), ("quiet", False))
        self.assertEqual(self.tick(room=4 * GB, busy=True, given=True), ("working", False))

    def test_pressure_gives_back_only_between_requests(self):
        self.assertEqual(self.tick(room=600 * MB), ("pressure", True))
        self.assertEqual(self.tick(room=600 * MB, busy=True), ("pressure", False))
        self.assertEqual(self.tick(room=600 * MB, given=True), ("pressure", False))
        self.assertEqual(self.tick(psi=9.0), ("pressure", True))

    def test_danger(self):
        self.assertEqual(self.tick(room=200 * MB, busy=True), ("danger", False))
        self.assertEqual(self.tick(room=200 * MB), ("danger", True))


class PagesTest(unittest.TestCase):
    def test_resident(self):
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(__file__))) as f:
            f.write(os.urandom(4 * MB))
            f.flush()
            os.fsync(f.fileno())
            pages = memory.Pages(f.name)
            try:
                self.assertEqual(pages.resident(), 4 * MB)     # just written
            finally:
                pages.close()


DATA = os.urandom(3 * MB + 123)


HELP = os.urandom(MB // 2 + 7)
D, MOBILE, E4B = catalog.DEFAULT, "gemma-4-e2b-mobile", "gemma-4-e4b"
GGUF, HELPER = catalog.MODELS[D]["stored"], catalog.MODELS[D]["helper"][1]
FILES = (("a/b", GGUF, len(DATA)), ("c/d", HELPER, len(HELP)))


PHONE = os.urandom(MB + 5)
STORED = "gemma-4-e2b-mobile.safetensors"
BIG, BIG_HELP = os.urandom(MB + 77), os.urandom(MB // 4 + 3)
BIG_STORED, BIG_HELPER = catalog.MODELS[E4B]["stored"], catalog.MODELS[E4B]["helper"][1]
SERVED = {"/e/f/": ("model.safetensors", PHONE), "/g/h/": (BIG_STORED, BIG), "/i/j/": (BIG_HELPER, BIG_HELP)}


class Fake(BaseHTTPRequestHandler):
    sha = None          # a wrong checksum to give out
    cut = 0             # number of answers that end too early
    piece = MB          # bytes such an answer still brings
    ranges = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/api/"):
            name, data = (GGUF, DATA) if "/a/b/" in self.path else (HELPER, HELP)
            for part, served in SERVED.items():
                if part in self.path:
                    name, data = served
            body = json.dumps([{"path": name, "size": len(data),
                                "lfs": {"oid": Fake.sha or hashlib.sha256(data).hexdigest()}}]).encode()
            self.send_response(200)
        else:
            data = DATA if self.path.startswith("/a/b/") else HELP
            data = SERVED.get(self.path[:5], (None, data))[1]
            rng = self.headers.get("Range")
            Fake.ranges.append(rng)
            start = int(rng[6:-1]) if rng else 0
            body = data[start:]
            self.send_response(206 if rng else 200)
            if rng:
                self.send_header("Content-Range", "bytes %d-%d/%d" % (start, len(data) - 1, len(data)))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Fake.cut and not self.path.startswith("/api/"):
            Fake.cut -= 1
            body = body[:Fake.piece]
        self.wfile.write(body)


def serve(srv):
    threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
    return srv


class DownloadTest(unittest.TestCase):
    def setUp(self):
        Fake.sha, Fake.cut, Fake.piece, Fake.ranges = None, 0, MB, []
        self.srv = serve(ThreadingHTTPServer(("127.0.0.1", 0), Fake))
        self.dir = tempfile.mkdtemp()
        usage = namedtuple("u", "total used free")
        self.free = mock.patch.object(download.shutil, "disk_usage", return_value=usage(0, 0, 100 * GB))
        self.disk = self.free.start()

    def tearDown(self):
        self.free.stop()
        self.srv.shutdown()
        self.srv.server_close()
        shutil.rmtree(self.dir)

    def downloader(self):
        return download.Downloader(self.dir, "http://127.0.0.1:%d" % self.srv.server_port, FILES, pause=0)

    def run_download(self, d=None):
        d = d or self.downloader()
        self.assertTrue(d.start())
        d.thread.join(20)
        return d

    def content(self, d, name=GGUF):
        with open(d.path(name), "rb") as f:
            return f.read()

    def test_never_starts_by_itself(self):
        d = self.downloader()
        self.assertFalse(d.busy())
        self.assertEqual(d.status()["download"]["state"], "idle")
        self.assertEqual(Fake.ranges, [])

    def test_both_files_then_known_after_restart_then_delete(self):
        d = self.run_download()
        self.assertEqual((d.state, d.sha_ok), ("done", True), d.error)
        self.assertEqual(self.content(d), DATA)
        self.assertEqual(self.content(d, HELPER), HELP)
        again = self.downloader()
        self.assertEqual((again.state, again.done), ("done", len(DATA) + len(HELP)))
        self.assertTrue(again.delete())
        self.assertEqual(os.listdir(self.dir), [])

    def test_resume_part_file(self):
        with open(os.path.join(self.dir, GGUF + ".part"), "wb") as f:
            f.write(DATA[:MB])
        d = self.run_download()
        self.assertEqual(Fake.ranges, ["bytes=%d-" % MB, None])
        self.assertEqual(self.content(d), DATA)

    def test_resume_after_lost_connection(self):
        Fake.cut = 2
        d = self.run_download()
        self.assertEqual(d.state, "done")
        self.assertEqual(Fake.ranges, [None, "bytes=%d-" % MB, "bytes=%d-" % (2 * MB), None])
        self.assertEqual(self.content(d), DATA)

    def test_gives_up_after_three_retries(self):
        Fake.cut, Fake.piece = 99, 0
        d = self.run_download()
        self.assertEqual(d.state, "error")
        self.assertIn("after 4 tries", d.error)
        self.assertIn("“Go on”", d.error)
        self.assertEqual(len(Fake.ranges), 4)

    def test_tries_are_counted_anew_while_bytes_come(self):
        Fake.cut = 99
        with mock.patch.object(sys.modules[__name__], "DATA", os.urandom(9 * MB)):
            d = self.run_download()
            self.assertEqual((d.state, self.content(d)), ("done", DATA), d.error)
        self.assertGreater(len(Fake.ranges), 9)

    def test_a_server_that_starts_again_each_time_is_given_up(self):
        Fake.cut = 99
        real = Fake.do_GET

        def get(handler):
            del handler.headers["Range"]        # it always sends the file from the start
            real(handler)

        with mock.patch.object(sys.modules[__name__], "DATA", os.urandom(9 * MB)), \
                mock.patch.object(Fake, "do_GET", get):
            d = self.run_download()
        self.assertEqual((d.state, len(Fake.ranges)), ("error", 5), d.error)

    def test_any_network_error_is_tried_again(self):
        real = http.client.HTTPResponse.read
        for error in (ssl.SSLError(1, "decryption failed or bad record mac"),
                      OSError(errno.EHOSTUNREACH, "No route to host")):
            reads = []

            def read(response, size=None):
                if size and size > 1000:
                    reads.append(size)
                    if len(reads) == 2:
                        raise error
                return real(response, size)

            with mock.patch.object(http.client.HTTPResponse, "read", read):
                d = self.run_download()
            self.assertEqual((d.state, self.content(d)), ("done", DATA), d.error)
            self.assertTrue(d.delete())

    def test_wrong_hash(self):
        Fake.sha = "0" * 64
        d = self.run_download()
        self.assertEqual((d.state, d.sha_ok), ("error", False))
        self.assertIn("damaged", d.error)
        self.assertEqual(os.listdir(self.dir), ["model.json"])

    def test_no_space(self):
        self.disk.return_value = self.disk.return_value._replace(free=GB)
        d = self.run_download()
        self.assertEqual(d.state, "error")
        self.assertIn("Not enough space", d.error)
        self.assertEqual(Fake.ranges, [])


class SdTest(unittest.TestCase):
    def test_test_file_is_removed(self):
        with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(__file__))) as d:
            r = sdtest.measure(d, None, test_size=8 << 20, reads=10)
            self.assertEqual((r["test"], r["source"]), ("sd_read", "test file"))
            self.assertGreater(r["mbs"], 0)
            self.assertEqual(os.listdir(d), [])


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
        shutil.rmtree(self.dir)

    def start(self, dev=True, demo=False, pibench="/nonexistent"):
        app = state.App(self.dir, demo=demo, pibench=pibench, sme=FAKE)
        srv = serve(server.make_server(app, ("127.0.0.1", 0), dev))
        self.servers.append(srv)
        return app, srv.server_port

    def call(self, port, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def post(self, port, path, body="{}"):
        return self.call(port, "POST", path, body, {"X-Small-Moe": "1"})

    def test_addresses(self):
        self.assertTrue(server.allowed("172.30.32.2", False))
        self.assertFalse(server.allowed("172.30.32.3", False))
        self.assertFalse(server.allowed("127.0.0.1", False))
        self.assertFalse(server.allowed("172.30.32.2", True))

    def test_foreign_address_refused(self):
        _, port = self.start(dev=False)
        for method, path in (("GET", "/api/state"), ("GET", "/"), ("POST", "/api/test/start")):
            self.assertEqual(self.call(port, method, path, headers={"X-Small-Moe": "1"})[0], 403)

    def test_post_without_header_refused(self):
        app, port = self.start()
        with mock.patch.object(app.downloaders[D], "start") as start:
            for path in ("/api/model/download", "/api/model/remove", "/api/settings"):
                self.assertEqual(self.call(port, "POST", path, "{}")[0], 403)
            start.assert_not_called()

    def test_state_pages_and_settings(self):
        app, port = self.start()
        app.sample()
        status, data = self.call(port, "GET", "/api/state")
        s = json.loads(data)
        self.assertEqual(status, 200)
        for key in ("version", "demo", "engine", "pi", "memory", "models", "layers", "tests",
                    "settings", "history", "requests", "wordlists"):
            self.assertIn(key, s)
        self.assertEqual((s["version"], s["layers"], s["requests"]), (state.VERSION, None, []))
        self.assertEqual(s["engine"]["state"], "no_model")
        self.assertEqual(s["settings"], {"idle_minutes": 10, "reserve_mb": 700, "read_cores": 0, "write_cores": 0,
                                         "expert_mb": 0, "context": 8192, "word_list": "all",
                                         "keep_tool_list": True, "debug_log": False, "short_answer": "Done.",
                                         "power_price": 0, "power_watts": 5, "device_price": 0,
                                         "device_years": 5, "currency": "€", "model": "gemma-4-e2b",
                                         "think": {m: True for m in catalog.MODELS}})
        for path in ("/", "//app.js", "/style.css"):
            self.assertEqual(self.call(port, "GET", path)[0], 200)
        self.assertEqual(self.call(port, "GET", "/../server.py")[0], 404)
        self.assertEqual(self.call(port, "GET", "/v1/models")[0], 404)
        self.assertEqual(self.post(port, "/api/settings", '{"reserve_mb": 900, "write_cores": 3}')[0], 200)
        self.assertEqual(app.settings.get()["reserve_mb"], 900)
        for bad in ('{"reserve_mb": 1}', '{"x": 1}', '{"idle_minutes": "5"}', "[1]", "nope", "{}",
                    '{"write_cores": 5}', '{"threads": 3}', '{"word_list": "../x"}', '{"word_list": "none"}'):
            self.assertEqual(self.post(port, "/api/settings", bad)[0], 400, bad)
        with open(os.path.join(self.dir, "options.json"), "w") as f:
            json.dump({"reserve_mb": 800}, f)
        self.assertEqual(app.settings.get()["reserve_mb"], 800)
        for path, body in (("/api/model/stop", {"model": D}), ("/api/model/remove", {"model": D}),
                           ("/api/wake", {})):
            self.assertEqual(self.post(port, path, json.dumps(body))[0], 200, path)
        for path in ("/api/model/delete", "/api/download/start", "/api/convert/start"):      # gone
            self.assertEqual(self.post(port, path)[0], 404, path)
        status, data = self.post(port, "/api/chat", '{"messages": [{"role": "user", "content": "hi"}]}')
        self.assertEqual(status, 503)

    def test_demo(self):
        _, port = self.start(demo=True)
        s = json.loads(self.call(port, "GET", "/api/state")[1])
        self.assertTrue(s["demo"])
        self.assertEqual(len(s["history"]), 120)
        m = s["memory"]
        self.assertEqual(m["available"], m["room"] + m["model_resident"])
        self.assertEqual(len(s["layers"]), 42)
        m = s["models"]
        self.assertEqual((m["in_use"], m["by"], m["start"]), (E4B, "program", D))
        self.assertTrue(m["all"][D]["ready"] and m["all"][MOBILE]["downloading"])
        self.assertFalse(m["all"]["ling-3-tiny"]["downloaded"])
        self.assertEqual(list(s["models"]["all"]), list(catalog.MODELS))
        self.assertEqual(s["models"]["all"][E4B]["download"], 5154941280 + 59678240)
        self.assertEqual(s["models"]["all"][E4B]["warnings"], {})     # the demo's Pi has 8 GB
        self.assertTrue(s["cost"]["filled"])                    # made-up prices
        self.assertGreater(s["cost"]["total"]["both"], 0)
        self.assertGreater(s["settings"]["device_price"], 0)
        for path in ("/api/cost/reset", "/api/model/download", "/api/model/stop", "/api/model/remove",
                     "/api/model/use", "/api/model/prepare", "/api/test/start", "/api/wordlist/build"):
            status, data = self.post(port, path)
            self.assertEqual((status, json.loads(data)["ok"]), (200, False))
        data = self.post(port, "/api/chat", '{"messages": []}')[1]
        self.assertIn(b"demo data", data)
        self.assertIn(b'"thought"', data)

    def test_pi_test_reads_json_lines(self):
        fake = os.path.join(self.dir, "pibench")
        with open(fake, "w") as f:
            f.write('#!/bin/sh\necho \'{"test":"ram_read","threads":1,"gbs":2.5}\'\necho junk\n')
        os.chmod(fake, 0o755)
        app, port = self.start(pibench=fake)
        card = {"test": "sd_read", "mbs": 1, "ms": 1}
        with mock.patch.object(state.sdtest, "measure", return_value=card):
            self.assertEqual(self.post(port, "/api/test/start")[0], 200)
            for _ in range(200):
                if not app.tests.running:
                    break
                time.sleep(0.05)
        self.assertEqual(app.tests.status()["results"],
                         [{"test": "ram_read", "threads": 1, "gbs": 2.5}, card])

    def test_only_the_dashboard_port_without_demo_has_no_numbers(self):
        app, port = self.start()
        s = json.loads(self.call(port, "GET", "/api/state")[1])
        self.assertEqual((s["layers"], s["requests"], s["history"], s["tests"]["results"]),
                         (None, [], [], []))


class ChatTest(unittest.TestCase):
    def test_same_as_llama_cpp(self):
        with open(os.path.join(HERE, "data", "chats.json"), encoding="utf-8") as f:
            chats = json.load(f)
        self.assertEqual(len(chats), 10)
        for c in chats:     # llama-server leaves <bos> to its tokenizer
            self.assertEqual(chat.render(c["messages"]), "<bos>" + c["prompt"])

    def test_tools_same_as_llama_cpp(self):
        with open(os.path.join(HERE, "data", "toolchats.json"), encoding="utf-8") as f:
            chats = json.load(f)
        self.assertEqual(len(chats), 8)
        for c in chats:
            self.assertEqual(chat.render(c["messages"], c["tools"]), "<bos>" + c["prompt"])

    def test_refused(self):
        for bad in (None, [], [{"role": "function", "content": "x"}], [{"role": "user", "content": 5}],
                    [{"role": "assistant", "tool_calls": [{"function": {"name": "a", "arguments": "{"}}]}],
                    [{"role": "user", "content": [{"type": "image_url"}]}],
                    [{"role": "assistant", "tool_calls": [{}]}]):
            with self.assertRaises(chat.BadChat):
                chat.render(bad)


def gguf_vocab(path, tokens, types):
    def text(s):
        return struct.pack("<Q", len(s.encode())) + s.encode()

    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 3))
        f.write(text("general.name") + struct.pack("<I", 8) + text("x"))
        f.write(text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)))
        f.write(b"".join(text(t) for t in tokens))
        f.write(text("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types)))
        f.write(struct.pack("<%di" % len(types), *types))


VOCAB = ["<eos>", "<0x41>", "\u2581the", "123", "!?", "\U0001f355", "def", "\u2581ýs", "\u2581سلام", "می\u200c",
         "\u2581Привет", "中", "क", "\u2581Łódź", "\u2581("]
TYPES = [3, 6] + [1] * (len(VOCAB) - 2)


class WordlistTest(unittest.TestCase):
    def test_scripts(self):
        def kept(scripts, extra=()):
            return {VOCAB[i] for i in wordlist.select(VOCAB, TYPES, scripts, extra)}

        base = {"<eos>", "<0x41>", "\u2581the", "123", "!?", "\U0001f355", "def", "\u2581("}
        with mock.patch.object(wordlist, "SMALL", 2):
            self.assertEqual(kept(["latin"]), base | {"\u2581ýs", "\u2581Łódź"})
            self.assertEqual(kept(["arabic"]), base | {"\u2581سلام", "می\u200c"})   # plain A-Z stays
            self.assertEqual(kept(["other"]), base | {"\u2581Привет", "中", "क"})
            self.assertEqual(kept(["arabic"], ["Łódź"]), base | {"\u2581سلام", "می\u200c", "\u2581Łódź"})
            self.assertEqual([(x["id"], x["name"], x["words"]) for x in wordlist.table(wordlist.count(VOCAB))][-3:],
                             [("latin", "Latin", 6), ("arabic", "Arabic", 2), ("other", "Other", 3)])
        with self.assertRaises(ValueError):
            wordlist.select(VOCAB, TYPES, ["klingon"])

    def test_script_names(self):
        for letter, name in (("a", "latin"), ("é", "latin"), ("Ａ", "latin"), ("ب", "arabic"), ("Б", "cyrillic"),
                             ("λ", "greek"), ("א", "hebrew"), ("क", "devanagari"), ("\u094d", "devanagari"),
                             ("中", "han"), ("々", "han"), ("ひ", "kana"), ("ア", "kana"), ("ｱ", "kana"),
                             ("ー", "kana"), ("한", "hangul"), ("ไ", "thai"), ("ব", "bengali")):
            self.assertEqual(wordlist.script(letter), name, letter)
        for sign in "1!€😀▁\u0301\u200cʼµª™ℝ𝐀٣":
            self.assertIsNone(wordlist.script(sign), sign)
        self.assertEqual((wordlist.title("kana"), wordlist.title("han")), ("Hiragana/Katakana", "Han"))

    def test_read_gguf_and_write(self):
        with tempfile.TemporaryDirectory() as d:
            gguf_vocab(os.path.join(d, "v.gguf"), VOCAB, TYPES)
            out = os.path.join(d, "l.txt")
            self.assertEqual(wordlist.build(os.path.join(d, "v.gguf"), out, ["latin", "arabic"]),
                             (12, len(VOCAB)))
            with open(out) as f:
                self.assertEqual(f.read().split()[:3], ["0", "1", "2"])
            with self.assertRaises(ValueError):
                wordlist.read_vocab(out)


class EngineBase(unittest.TestCase):
    """The whole app with the fake engine program."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        folder = os.path.join(self.dir, "model")
        os.makedirs(folder)
        gguf_vocab(os.path.join(folder, GGUF), VOCAB, TYPES)
        with open(os.path.join(folder, HELPER), "wb") as f:
            f.write(b"helper")
        self.files = tuple(("a/b", n, os.path.getsize(os.path.join(folder, n)))
                           for n in (GGUF, HELPER))
        self.app = state.App(self.dir, sme=FAKE, files=dict({D: self.files}, **self.more_files()),
                             pauses=(0.05, 0.1), **self.more())
        self.servers = []
        self.app.tick()                     # starts the conversion
        self.wait(lambda: not self.app.converter.running)
        self.app.engine.start()
        self.wait(lambda: os.path.exists(self.app.converter.out + ".log"))

    def more(self):
        """More arguments for the app."""
        return {}

    def more_files(self):
        """The downloads of models besides the default one."""
        return {}

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
        self.app.engine.close()
        shutil.rmtree(self.dir)

    def wait(self, ready):
        for _ in range(200):
            if ready():
                return
            time.sleep(0.05)
        self.fail("timed out")

    def told(self):
        with open(self.app.converter.out + ".log", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def server(self, handler):
        srv = serve(server.make_server(self.app, ("127.0.0.1", 0), True, handler))
        self.servers.append(srv)
        return srv.server_port

    def request(self, port, path, body, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        headers = {"Content-Type": "application/json"} if headers is None else headers
        c.request("POST" if body is not None else "GET", path,
                  json.dumps(body) if body is not None else None, headers)
        r = c.getresponse()
        data = r.read().decode()
        c.close()
        return r.status, data

    def ask(self, text, **more):
        body = dict({"messages": [{"role": "user", "content": text}]}, **more)
        return self.request(self.server(server.Api), "/v1/chat/completions", body)



class UnsuitableTest(unittest.TestCase):
    def test_a_processor_that_cannot_run_it_is_not_tried_again(self):
        e = engine.Engine(lambda: ["/bin/sh", "-c", "exit %d" % engine.UNSUITABLE], pauses=(0.01,))
        e.start()
        self.addCleanup(e.close)
        for _ in range(200):
            if e.error:
                break
            time.sleep(0.02)
        time.sleep(0.5)         # some more turns of its thread
        self.assertEqual((e.fails, e.status()["state"]), (1, "stopped"))
        self.assertIn("Raspberry Pi 5", e.error)
        self.assertEqual(list(e.follow(e.submit({"text": "hi"}))), [("error", e.error)])


class EngineTest(EngineBase):
    def test_converted_and_layers(self):
        self.assertEqual(len(self.app.layers()), 35)
        self.assertEqual(self.app.layers()[1], (32768, 16384))
        self.assertEqual(len(self.app.resident()[1]), 35)
        self.assertEqual(self.told()[0], {"args": ["-t", "0", "-c", "8192"]})

    def test_api_answer_and_log(self):
        status, data = self.ask("hi", temperature=0, stop="x")
        self.assertEqual(status, 200, data)
        r = json.loads(data)
        self.assertEqual(r["choices"][0]["message"]["content"], "Hello there سلام")
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        self.assertEqual(r["usage"], {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23,
                                         "prompt_tokens_details": {"cached_tokens": 5}})
        sent = self.told()[-1]
        self.assertEqual(sent["text"], "<bos><|turn>system\n<|think|>\n<turn|>\n"
                                       "<|turn>user\nhi<turn|>\n<|turn>model\n")
        self.assertEqual((sent["temp"], sent["top_k"], sent["top_p"], sent["max"], sent["stop"]),
                         (0, 64, 0.95, 4096, ["x"]))
        entry = self.app.log[-1]
        self.assertEqual((entry["from"], entry["read"], entry["written"], entry["draft_ok"]), ("api", 15, 3, 2))
        with open(os.path.join(self.dir, "requests.json")) as f:
            self.assertNotIn("Hello", f.read())

    def test_temperature_nobody_asked_for(self):
        for more, want in (({}, 1.0), ({"tools": [LIGHT]}, 1.0), ({"tools": [LIGHT], "temperature": 0.8}, 0.8)):
            self.assertEqual(self.ask("hi", **more)[0], 200)
            self.assertEqual(self.told()[-1]["temp"], want, more)

    def test_api_without_v1(self):
        port = self.server(server.Api)
        body = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.request(port, "/models", None), self.request(port, "/v1/models", None))
        self.assertEqual(self.request(port, "/chat/completions", body)[0], 200)
        for path in ("/v1/v1/models", "/", "/v1"):
            self.assertEqual(self.request(port, path, None)[0], 404, path)

    def test_api_stream_length_and_models(self):
        status, data = self.ask("hi", stream=True, max_tokens=2, stream_options={"include_usage": True})
        self.assertEqual(status, 200)
        events = [line[6:] for line in data.split("\n\n") if line]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]),
                         "Hello there")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 2)
        status, data = self.request(self.server(server.Api), "/v1/models", None)
        listed = json.loads(data)["data"]
        self.assertEqual([(x["id"], x["status"]) for x in listed], [(D, {"value": "loaded"})])

    def test_api_model_limits(self):
        self.app.settings.set({"context": 4096})
        about = json.loads(self.request(self.server(server.Api), "/v1/models", None)[1])["data"][0]
        self.assertEqual((about["context_length"], about["max_model_len"], about["max_completion_tokens"]),
                         (4096, 4096, 1024))
        self.assertEqual(about["name"], catalog.MODELS[catalog.DEFAULT]["name"])
        self.assertAlmostEqual(about["created"], time.time(), delta=600)
        port = self.server(server.Api)
        self.assertEqual(json.loads(self.request(port, "/v1/models/gemma-4-e2b", None)[1]), about)
        self.assertEqual(self.request(port, "/v1/models/other", None)[0], 404)

    def test_contexts(self):
        """The page and the configuration page offer the same lengths, up to the model's limit."""
        with open(os.path.join(HERE, "..", "small_moe", "config.yaml")) as f:
            line = [x for x in f if x.startswith("  context: list(")][0]
        self.assertEqual([int(n) for n in line[line.index("(") + 1:line.index(")")].split("|")],
                         list(catalog.CONTEXTS))
        for name, m in catalog.MODELS.items():
            offered = self.app.state()["models"]["all"][name]["contexts"]
            self.assertEqual([n for n, _ in offered], [n for n in catalog.CONTEXTS if n <= m["context"]])
            self.assertEqual(offered, sorted(offered, key=lambda c: c[1]))
        self.assertIn(self.app.settings.get()["context"], catalog.CONTEXTS)
        self.app.settings.set({"context": 65536})
        self.assertEqual(self.app.command()[-2:], ["-c", "65536"])
        with self.assertRaises(ValueError):
            self.app.settings.set({"context": 262144})
        # a model that takes less than what is set
        with mock.patch.dict(catalog.MODELS[catalog.DEFAULT], context=32768):
            self.assertEqual(self.app.context_of(catalog.DEFAULT), 32768)
            self.assertEqual(self.app.command()[-2:], ["-c", "32768"])
            self.assertEqual(catalog.contexts(catalog.DEFAULT)[-1][0], 32768)

    def test_api_refusals(self):
        port = self.server(server.Api)
        ok = {"messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(self.request(port, "/v1/chat/completions", ok, {"Content-Type": "text/plain"})[0], 415)
        for bad in ({}, dict(ok, temperature=9), dict(ok, tools=[{}]), dict(ok, n=2), dict(ok, max_tokens=0),
                    dict(ok, stop=[1]), dict(ok, functions=[{}]), dict(ok, tool_choice="required"),
                    dict(ok, response_format={"type": "json_object"})):
            self.assertEqual(self.request(port, "/v1/chat/completions", bad)[0], 400, bad)
        self.assertEqual(self.request(port, "/api/state", None)[0], 404)
        self.app.memory_state = "danger"
        self.assertEqual(self.request(port, "/v1/chat/completions", ok)[0], 503)

    def test_chat_box(self):
        status, data = self.request(self.server(server.Dashboard), "/api/chat",
                                    {"messages": [{"role": "user", "content": "hi"}]}, {"X-Small-Moe": "1"})
        lines = [json.loads(x) for x in data.splitlines()]
        self.assertEqual("".join(x.get("text", "") for x in lines), "Hello there سلام")
        self.assertIn("done", lines[-1])
        self.assertEqual(self.app.log[-1]["from"], "chat")

    def test_engine_error_line(self):
        status, data = self.ask("FAIL")
        self.assertEqual(status, 400)
        self.assertIn("too long", data)
        self.assertEqual(self.app.engine.status()["error"], "")     # not an error of the engine
        self.assertEqual(self.ask("hi")[0], 200)

    def test_restart_after_crash_with_growing_pause(self):
        first = self.app.engine.pid()
        status, data = self.ask("CRASH")
        self.assertEqual(status, 500, data)
        self.assertEqual(self.app.engine.fails, 1)
        self.wait(lambda: self.app.engine.pid() not in (None, first))
        self.assertEqual(self.ask("CRASH")[0], 500)
        self.assertEqual(self.app.engine.fails, 2)
        self.wait(lambda: self.app.engine.pid() is not None)
        self.assertEqual(self.ask("hi")[0], 200)
        self.assertEqual(self.app.engine.fails, 0)

    def test_crash_while_idle(self):
        first = self.app.engine.pid()
        os.kill(first, 9)
        self.wait(lambda: self.app.engine.pid() not in (None, first))
        self.assertEqual(self.ask("hi")[0], 200)

    def test_model_stays_with_much_room(self):
        with mock.patch.object(state, "meminfo", return_value=(8 * GB, 4 * GB)), \
                mock.patch.object(state, "psi_some10", return_value=0.0):
            self.app.tick()
            self.app.engine.last_used -= 3601
            self.app.tick()
            self.assertEqual(self.app.memory_state, "working")
            self.assertEqual(self.app.engine.status()["state"], "ready")
            self.assertEqual(self.ask("hi")[0], 200)
            self.assertNotIn("quiet", [x.get("cmd") for x in self.told()])

    def cmds(self):
        return [x.get("cmd") for x in self.told()]

    def test_model_loaded_once_after_a_start(self):
        def tick(available):
            with mock.patch.object(state, "meminfo", return_value=(8 * GB, available)), \
                    mock.patch.object(state, "psi_some10", return_value=0.0):
                self.app.tick()

        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        tick(500 * MB)                          # low: not loaded
        self.wait(lambda: self.app.engine.status()["state"] == "quiet")
        self.assertNotIn("wake", self.cmds())
        self.app.engine.send("wake")
        self.wait(lambda: "wake" in self.cmds())       # the fake engine writes its log a bit later
        before = self.cmds().count("wake")
        tick(700 * MB + 1000)                   # enough now, but not for the model too
        self.assertFalse(self.app._preloaded)
        tick(4 * GB)
        tick(4 * GB)
        self.assertEqual(self.ask("hi")[0], 200)        # a question while it loads just works
        self.assertEqual(self.cmds().count("wake"), before + 1)

    def test_engine_knobs(self):
        status, data = self.ask("hi", sme_try={"cap": 2, "tile_kb": 64, "prefetch": 0, "guess": -1})
        self.assertEqual(status, 200, data)
        self.assertEqual(self.told()[-1]["try"],
                         {"cap": 2, "tile_kb": 64, "prefetch": 0, "guess": -1, "read_cap": 0, "debug": 0})
        self.assertEqual(self.ask("hi")[0], 200)           # the user's own cores again
        self.assertEqual(self.told()[-1]["try"], {"cap": 0, "read_cap": 0, "guess": -1, "debug": 0})
        n = len(self.told())
        for bad in ({"cap": 5}, {"cap": True}, {"cap": "2"}, {"tile_kb": 8}, {"guess": 1.5},
                    {"other": 1}, [], None, 3):
            self.assertEqual(self.ask("hi", sme_try=bad)[0], 400, bad)
        self.assertEqual(len(self.told()), n)

    def test_answer_line_has_the_engine_times(self):
        def line(text):
            with mock.patch.object(state, "report") as report:
                self.assertEqual(self.ask(text)[0], 200)
                self.wait(lambda: report.called)
            return report.call_args[0][1]

        got = line("TIMES")
        self.assertEqual((got["cap"], got["parts"]),
                         (2, {"read": {"matrix": 3.5}, "write": {"attention": 1}}))
        self.assertNotIn("parts", self.app.log[-1])
        got = line("hi")                        # an older engine
        self.assertNotIn("cap", got)
        self.assertNotIn("parts", got)

    def test_quiet_and_wake(self):
        self.app._preloaded = True
        with mock.patch.object(state, "meminfo", return_value=(8 * GB, 1200 * MB)), \
                mock.patch.object(state, "psi_some10", return_value=0.0):
            self.app.tick()
            self.assertEqual(self.app.memory_state, "working")
            self.app.engine.last_used -= 601
            self.app.tick()
            self.wait(lambda: self.told()[-1] == {"cmd": "quiet"})
            self.assertEqual(self.app.engine.status()["state"], "quiet")
            self.assertEqual(self.app.memory_state, "quiet")
            self.app.wake()
            self.wait(lambda: self.told()[-1] == {"cmd": "wake"})
            self.assertEqual(self.app.engine.status()["state"], "ready")
            self.app.tick()
            self.assertEqual(self.app.memory_state, "working")
            self.app.engine.send("quiet")
            self.assertEqual(self.ask("hi")[0], 200)
            self.assertEqual([x.get("cmd") for x in self.told()[-3:]], ["quiet", "wake", None])

    def test_pressure_gives_back(self):
        with mock.patch.object(state, "meminfo", return_value=(8 * GB, 500 * MB)), \
                mock.patch.object(state, "psi_some10", return_value=0.0):
            self.app.tick()
            self.wait(lambda: self.app.engine.status()["state"] == "quiet")
            self.assertEqual(self.app.memory_state, "pressure")

    def test_word_list_build_and_settings_restart(self):
        first = self.app.engine.pid()
        self.assertTrue(self.app.wordlists.build(["latin", "arabic"], "Łódź\n"))
        self.app.wordlists.thread.join(10)
        status = self.app.wordlists.status()
        self.assertEqual(status["lists"], [{"name": "arabic-latin-extra", "words": 12}])
        self.assertEqual(status["total"], len(VOCAB))
        self.assertEqual(self.app.engine.pid(), first)
        self.app.set_settings({"word_list": "arabic-latin-extra", "read_cores": 3, "context": 4096})
        self.wait(lambda: self.app.engine.pid() not in (None, first))
        self.assertEqual(self.ask("hi")[0], 200)
        path = os.path.join(self.dir, "wordlists", "arabic-latin-extra.txt")
        self.assertEqual([x for x in self.told() if "args" in x][-1],
                         {"args": ["-t", "0", "-c", "4096", "-l", path]})
        for languages, extra in (([], ""), (["../x"], ""), ("latin", ""), (["latin"], "a" * 61)):
            with self.assertRaises(ValueError):
                self.app.wordlists.build(languages, extra)

    def test_word_list_build_and_use(self):
        first = self.app.engine.pid()
        self.assertTrue(self.app.wordlists.build(["latin", "arabic"], "", True))
        self.app.wordlists.thread.join(10)
        self.assertEqual(self.app.settings.get()["word_list"], "arabic-latin")
        last = self.app.wordlists.status()["last"]
        self.assertEqual((last["name"], last["words"] > 0), ("arabic-latin", True))
        self.wait(lambda: self.app.engine.pid() not in (None, first))
        self.assertEqual(self.ask("hi")[0], 200)
        self.assertIn(os.path.join(self.dir, "wordlists", "arabic-latin.txt"),
                      [x for x in self.told() if "args" in x][-1]["args"])

    def test_delete_model_stops_engine(self):
        self.app.remove_model(D)
        self.assertIsNone(self.app.engine.pid())        # stopped before the files went
        self.assertEqual(os.listdir(os.path.join(self.dir, "model")), ["gemma.sme.log"])
        self.assertEqual(self.ask("hi")[0], 503)

    def test_convert_failure_is_shown_and_not_repeated(self):
        os.remove(self.app.converter.out)
        with mock.patch.dict(os.environ, {"FAKE_CONVERT_FAIL": "1"}):
            self.app.tick()
            self.wait(lambda: not self.app.converter.running)
        self.assertIn("no luck", self.app.converter.error)
        self.app.tick()
        self.assertFalse(self.app.converter.running)
        self.wait(lambda: self.app.engine.pid() is None)


    def job(self, text, **more):
        return self.app.ask(dict({"messages": [{"role": "user", "content": text}]}, **more), "api").job

    def starts(self):
        return len([x for x in self.told() if "args" in x])

    def test_engine_dies_while_it_loads_for_a_request(self):
        e = self.app.engine
        e.send("quiet")
        self.wait(lambda: e.quiet)
        real = e._write

        def write(message):
            if message.get("cmd") == "wake":        # as when Linux ends it for want of memory
                os.kill(e.process.pid, signal.SIGKILL)
                e.process.wait()
            real(message)

        with mock.patch.object(e, "_write", write):
            status, data = self.ask("hi")
        self.assertIn("The engine stopped (code -9)", data)
        self.assertNotIn("handling", data)

    def test_those_who_leave_free_their_place(self):
        e = self.app.engine
        events = e.follow(self.job("LONG"))
        next(events)
        waiting = [self.job("hi") for _ in range(engine.QUEUE - 1)]
        with self.assertRaises(engine.Unavailable):
            self.job("hi")
        for job in waiting:
            e.cancel(job)
        self.assertEqual((e.waiting, e.status()["waiting"]), (1, 0))
        last = self.job("hi")
        events.close()
        self.assertEqual(list(e.follow(last))[-1][0], "done")
        self.wait(lambda: e.waiting == 0)

    def test_a_crash_does_not_fail_those_who_wait(self):
        self.app.engine.pauses = (0.3,)
        jobs = [self.job("CRASH"), self.job("hi"), self.job("hi")]
        self.assertEqual([list(self.app.engine.follow(j))[-1][0] for j in jobs], ["error", "done", "done"])

    def test_an_engine_that_hangs_after_stop_is_ended_soon(self):
        e = self.app.engine
        e.stop_silence = 0.5
        job = self.job("LONG")
        events = e.follow(job)
        next(events)
        os.kill(e.pid(), signal.SIGSTOP)
        e.cancel(job)
        start = time.monotonic()
        self.assertEqual(list(events)[-1], ("error", "The engine stopped during the answer."))
        self.assertLess(time.monotonic() - start, 5)
        self.assertEqual(self.ask("hi")[0], 200)

    def test_exit_code_of_an_engine_that_is_still_ending(self):
        with mock.patch("builtins.print"):
            status, data = self.ask("LINGER")
        self.assertEqual(status, 500, data)
        self.assertIn("code 3", self.app.engine.status()["error"])

    def test_wait_while_nothing_comes(self):
        self.app.engine.wait_every = 0.1
        kinds = [kind for kind, _ in self.app.engine.follow(self.job("SLOW"))]
        self.assertGreaterEqual(kinds.count("wait"), 2, kinds)
        self.assertEqual((kinds[-1], "text" in kinds), ("done", True))

    def test_an_error_line_is_about_one_request(self):
        e = self.app.engine
        self.assertEqual(list(e.follow(self.job("FAIL"))), [("refused", "too long")])
        self.assertEqual(e.status()["error"], "")

    def test_engine_error_goes_once_it_answers_again(self):
        e, first = self.app.engine, self.app.engine.pid()
        with mock.patch("builtins.print"):
            os.kill(first, signal.SIGKILL)
            self.wait(lambda: e.pid() not in (None, first))
        self.assertIn("stopped", e.status()["error"])
        list(e.follow(self.job("FAIL")))            # no good answer, but it answers
        self.assertEqual(e.status()["error"], "")

    def test_how_far_the_reading_is(self):
        e = self.app.engine
        e.silence = 0.5         # each line starts the clock anew: the reading takes longer than this
        self.assertIsNone(e.status()["reading"])
        job = self.job("SLOW")
        self.wait(lambda: e.status()["reading"] in ([2, 4], [3, 4]))
        self.assertEqual(self.app.state()["engine"]["reading"][1], 4)
        self.assertEqual(list(e.follow(job))[-1][0], "done")
        self.assertIsNone(e.status()["reading"])

    def test_error_line_of_an_unreadable_request(self):
        self.app.engine.silence = 3
        self.assertEqual(list(self.app.engine.follow(self.job("UNREADABLE"))),
                         [("refused", "the line could not be read")])

    def test_seed(self):
        for seed in (0, 7, 2 ** 32 - 1):
            self.assertEqual(self.ask("hi", seed=seed)[0], 200)
            self.assertEqual(self.told()[-1]["seed"], seed)
        for more in ({}, {"seed": None}):
            self.assertEqual(self.ask("hi", **more)[0], 200)
            self.assertNotIn("seed", self.told()[-1])
        for bad in (-1, 2 ** 32, 1.5, "1", True):
            self.assertEqual(self.ask("hi", seed=bad)[0], 400, bad)

    def test_max_tokens_counts_when_the_newer_field_is_null(self):
        self.assertEqual(self.ask("hi", max_completion_tokens=None, max_tokens=50)[0], 200)
        self.assertEqual(self.told()[-1]["max"], 50)

    def test_word_list_in_use_built_again_starts_the_engine_once(self):
        first = self.app.engine.pid()
        self.assertTrue(self.app.wordlists.build(["latin"], "", True))
        self.app.wordlists.thread.join(10)
        self.wait(lambda: self.app.engine.pid() not in (None, first) and self.starts() == 2)
        self.app.tick()
        time.sleep(0.05)
        self.assertTrue(self.app.wordlists.build(["latin"], "", True))
        self.app.wordlists.thread.join(10)
        time.sleep(0.5)
        self.app.tick()
        self.wait(lambda: self.starts() == 3)
        self.app.tick()
        time.sleep(0.5)
        self.assertEqual(self.starts(), 3)

    def test_file_of_a_stopped_card_test_is_removed(self):
        path = os.path.join(self.dir, sdtest.TEMP)
        with open(path, "wb") as f:
            f.write(b"x")
        state.Tests(self.dir, lambda: None, "/nonexistent")
        self.assertFalse(os.path.exists(path))


def tool(name, properties, required=()):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


LIGHT = tool("light", {"name": {"type": "string"}, "level": {"type": "integer", "minimum": 0, "maximum": 100},
                       "on": {"type": "boolean"}}, ["name"])


def matches(template, text):
    """What the engine's forced form allows, for the tests (ENGINE.md, "Round 3")."""
    seen = set()

    def go(i, at):
        if (i, at) in seen:
            return False
        seen.add((i, at))
        if i == len(template):
            return at == len(text)
        part = template[i]
        if "jump" in part:
            return any(go(j, at) for j in part["jump"])
        if "text" in part:
            ends = [at + len(part["text"])] if text.startswith(part["text"], at) else []
        elif "one_of" in part:
            ends = [at + len(v) for v in part["one_of"] if text.startswith(v, at)]
        else:
            ends = []
            for end in range(at + 1 if "int" in part else at, len(text) + 1):
                piece = text[at:end]
                if "int" in part:
                    fits = piece.lstrip("-").isdigit() and part["int"][0] <= int(piece) <= part["int"][1]
                else:
                    most = part.get("raw", part.get("string"))      # letters; below 0: any
                    fits = tools.Q not in piece and (most < 0 or len(piece) <= most)
                if fits:
                    ends.append(end)
        return any(go(j, end) for end in ends for j in part.get("next", [i + 1]))

    return go(0, 0)


def well_formed(template):
    """The engine's rules for "next" and "jump"."""
    n = len(template)
    for i, part in enumerate(template):
        for key in ("next", "jump"):
            if key in part and not (part[key] and all(i < j <= n for j in part[key])):
                return False
        if "jump" in part and len(part) != 1:
            return False
    return n <= tools.PARTS


class ToolsTest(unittest.TestCase):
    def allowed(self, choices, text):
        return any(matches(t, text) for t in choices)

    def test_choices_of_a_call(self):
        c = tools.choices_calls([LIGHT])
        self.assertEqual(len(c), 1)                     # one template for each tool
        self.assertTrue(well_formed(c[0]))
        q = tools.Q
        for args in ({"name": "desk"}, {"name": "desk", "level": 30}, {"name": "a b", "on": True},
                     {"name": "x", "level": 0, "on": False}):
            text = "<|tool_call>call:light{%s}<tool_call|>" % ",".join(
                "%s:%s" % (k, tools.value(v)) for k, v in tools.pairs(args))
            self.assertTrue(self.allowed(c, text), text)
            self.assertEqual(tools.parse_calls(text), ("", [("light", args)]))
        for bad in ("level:101,name:%sa%s" % (q, q), "level:3", "name:desk", "on:true"):
            self.assertFalse(self.allowed(c, "<|tool_call>call:light{%s}<tool_call|>" % bad), bad)
        self.assertEqual(tools.choices_calls([tool("t", {})]),
                         [[{"text": "<|tool_call>call:t{}<tool_call|>"}]])

    def test_choices_of_json(self):
        schema = {"type": "object", "required": ["a", "b", "c", "d"], "properties": {
            "a": {"const": "x"}, "b": {"type": "string", "enum": ["y", "z"]}, "c": {"type": "number"},
            "d": {"type": "array", "items": {"type": "string"}}}}
        c = tools.choices_json(schema)
        for good in ({"a": "x", "b": "z", "c": 2, "d": ["hi"]}, {"a": "x", "b": "y", "c": -1.5, "d": ["q"]}):
            self.assertTrue(self.allowed(c, json.dumps(good)), good)

    def test_every_choice_of_optional_fields(self):
        # 4 fields, every mix of required and optional ones: exactly the calls
        # with all required fields, each field once and in order, are allowed.
        keys = "abcd"
        for need in range(16):
            required = [k for i, k in enumerate(keys) if need >> i & 1]
            t = tool("t", {k: {"type": "boolean"} for k in keys}, required)
            c = tools.choices_calls([t])
            self.assertTrue(well_formed(c[0]))
            for have in range(16):
                chosen = [k for i, k in enumerate(keys) if have >> i & 1]
                text = "<|tool_call>call:t{%s}<tool_call|>" % ",".join(k + ":true" for k in chosen)
                self.assertEqual(self.allowed(c, text), have & need == need, (required, chosen))
            for bad in ("b:true,a:true", "a:true,a:true", ",a:true", "a:true,", "a:trueb:true"):
                self.assertFalse(self.allowed(c, "<|tool_call>call:t{%s}<tool_call|>" % bad), bad)

    def test_many_optional_fields(self):
        c = tools.choices_calls([tool("t", {"f%02d" % i: {"type": "boolean"} for i in range(40)})])
        self.assertTrue(well_formed(c[0]))
        for args in ("", "f00:true", "f39:false", "f03:true,f17:false,f38:true",
                     ",".join("f%02d:true" % i for i in range(40))):
            self.assertTrue(self.allowed(c, "<|tool_call>call:t{%s}<tool_call|>" % args), args)

    def test_lists_of_allowed_values(self):
        d = {"type": "array", "items": {"type": "string", "enum": ["light", "fan", "cover", "lock", "vacuum"]}}
        c = tools.choices_calls([tool("t", {"d": d, "n": {"type": "string"}})])
        self.assertTrue(well_formed(c[0]))
        q = tools.Q

        def call(values, more=""):
            return "<|tool_call>call:t{d:[%s]%s}<tool_call|>" % (",".join(q + v + q for v in values), more)

        for n in (1, 2, 3, 4):
            values = ["light", "fan", "cover", "lock"][:n]
            self.assertTrue(self.allowed(c, call(values)), n)
            self.assertTrue(self.allowed(c, call(values, ",n:%sx%s" % (q, q))), n)
        for bad in (call([]), call(["light"] * 5), call(["door"]), call(["fan"]).replace("]", ",]")):
            self.assertFalse(self.allowed(c, bad), bad)
        two = dict(d, minItems=2, maxItems=2)
        c = tools.choices_calls([tool("t", {"d": two}, ["d"])])
        self.assertEqual([self.allowed(c, call(["fan"] * n)) for n in (1, 2, 3)], [False, True, False])

    def test_empty_answer_sentences(self):
        def said(user, *results):
            return answers.confirmation([{"role": "user", "content": user}, {"role": "assistant"}]
                                        + [{"role": "tool", "content": r} for r in results])

        self.assertEqual(said("Turn on the lamp", '{"success": true}'), "Done.")
        self.assertEqual(said("چراغ را روشن کن", '{"response_type": "action_done", "data": {"failed": []}}'), "Done.")
        self.assertEqual(said([{"type": "text", "text": "Is the fan on? Turn it off."}], "true"), "Done.")
        messages = [{"role": "user", "content": "on"}, {"role": "tool", "content": "ok"}]
        self.assertEqual(answers.confirmation(messages, "انجام شد."), "انجام شد.")
        self.assertEqual(answers.confirmation(messages, ""), "")
        for bad in ('{"error": "no such device"}', '{"success": false}', "Error: unavailable", "", "false",
                    '{"response_type": "error"}', '{"data": {"failed": [{"name": "lamp"}]}}',
                    '{"result": [{"error_text": "x"}]}', '"Unable to find it"'):
            self.assertEqual(said("Turn on the lamp", bad), "", bad)
        self.assertEqual(said("Turn on both", '{"success": true}', '{"error": "x"}'), "")
        self.assertEqual(answers.confirmation([{"role": "user", "content": "hi"}]), "")

    def test_assist_tools(self):
        with open(os.path.join(HERE, "data", "assist_request.json")) as f:
            body = json.load(f)
        made = tools.choices_calls(tools.check(body["tools"]))
        self.assertEqual(len(made), len(body["tools"]))
        self.assertTrue(all(well_formed(t) for t in made))
        q = tools.Q
        calls = [("intent__HassTurnOn", {}), ("intent__HassTurnOff", {"area": "Blue Room", "domain": ["light"]}),
                 ("intent__HassTurnOn", {"name": "Window Blind", "device_class": ["blind", "curtain", "shade"]}),
                 ("light__HassLightSet", {"name": "Reading Lamp", "brightness": 30, "color": "red"}),
                 ("climate__HassClimateSetTemperature", {"temperature": 20.5, "area": "Attic Office"}),
                 ("intent__HassSetPosition", {"name": "Window Blind", "position": 40}),
                 ("intent__HassStartTimer", {"minutes": 5, "seconds": 30, "name": "tea"}),
                 ("media_player__HassMediaPause", {"area": "Blue Room"}),
                 ("media_player__HassSetVolumeRelative", {"volume_step": "up"}),
                 ("media_player__HassSetVolumeRelative", {"volume_step": -10, "name": "Speaker"}),
                 ("homeassistant__GetLiveContext", {"domain": "light"}),
                 ("homeassistant__GetLiveContext", {"domain": ["fan"], "area": "Attic Office"}),
                 ("llm__GetDateTime", {})]
        for name, args in calls:
            text = "<|tool_call>call:%s{%s}<tool_call|>" % (
                name, ",".join("%s:%s" % (k, tools.value(v)) for k, v in tools.pairs(args)))
            self.assertTrue(self.allowed(made, text), text)
            self.assertEqual(tools.parse_calls(text)[1], [(name, args)])
        for bad in ("light__HassLightSet{brightness:101}", "light__HassLightSet{domain:[%sfan%s]}" % (q, q),
                    "intent__HassSetPosition{}", "media_player__HassSetVolumeRelative{volume_step:%sx%s}" % (q, q),
                    "climate__HassClimateSetTemperature{name:%sa%s}" % (q, q), "unknown{}"):
            self.assertFalse(self.allowed(made, "<|tool_call>call:%s<tool_call|>" % bad), bad)

    def test_too_complex(self):
        for schema in ({"type": "object"}, {"anyOf": []}, {"anyOf": [{"type": "object"}]}, {"type": "array", "items": {"type": "array"}}, {}):
            with self.assertRaises(tools.TooComplex):
                tools.choices_calls([tool("t", {"a": schema})])
        with self.assertRaises(tools.TooComplex):
            tools.choices_calls([tool("t", {str(i): {"type": "boolean"} for i in range(300)})])
        with self.assertRaises(tools.TooComplex):
            tools.choices_calls([tool("t%d" % i, {}) for i in range(257)])
        with self.assertRaises(tools.TooComplex):
            tools.choices_json({"type": "string"})

    def test_text_is_as_written(self):
        q = tools.Q
        text = "<|tool_call>call:f{a:%sC:\\new \\\"x\\\"%s}<tool_call|>" % (q, q)
        self.assertEqual(tools.parse_calls(text)[1], [("f", {"a": 'C:\\new \\"x\\"'})])

    def test_parse(self):
        q = tools.Q
        text = "A <|tool_call>call:f{a:[1,%sx,}%s],b:{c:null,d:-2.5}}<tool_call|> B" % (q, q)
        self.assertEqual(tools.parse_calls(text),
                         ("A  B", [("f", {"a": [1, "x,}"], "b": {"c": None, "d": -2.5}})]))
        for bad in ("<|tool_call>call:f{a:", "<|tool_call>x"):
            self.assertEqual(tools.parse_calls(bad), (bad, []))

    def test_nothing_added_behind_a_long_beginning(self):
        system = {"role": "system", "content": "x " * 10000}
        text = chat.render([system, {"role": "user", "content": "Hi"}], [LIGHT])
        self.assertTrue(text.endswith("<|turn>user\nHi<turn|>\n<|turn>model\n"), text[-100:])

    def test_parse_normal_quotes(self):
        # in long chats the model sometimes writes JSON's quotes, not its own sign
        for body, want in (
                ('{id:"cover.garage"}', {"id": "cover.garage"}),
                ('{"id": "cover.garage", "n": 5, "l": ["a", "b"], "o": {"x": true}}',
                 {"id": "cover.garage", "n": 5, "l": ["a", "b"], "o": {"x": True}}),
                ('{a:"say \\"hi\\", you",b:kitchen light}', {"a": 'say "hi", you', "b": "kitchen light"}),
                ('{a:"Hello" she said}', {"a": '"Hello" she said'}),
                ('{a:"open}', {"a": '"open'}),
                ('{a:%s"x"%s}' % (tools.Q, tools.Q), {"a": '"x"'})):
            text = "<|tool_call>call:f%s<tool_call|>" % body
            self.assertEqual(tools.parse_calls(text), ("", [("f", want)]))

    def test_stream_holds_back_a_started_call(self):
        calls = server.Calls({"f"})
        self.assertEqual([calls.feed(p) for p in ("a <|to", "p b <|tool_", "call>call:f{}<tool_call|>")],
                         ["a ", "<|top b ", ""])
        rest, made = calls.end()
        self.assertEqual((rest, made[0]["function"]), ("", {"name": "f", "arguments": "{}"}))


class ToolApiTest(EngineBase):
    def body(self, **more):
        return dict({"messages": [{"role": "user", "content": "CALL"}], "tools": [LIGHT]}, **more)

    def post(self, body):
        status, data = self.request(self.server(server.Api), "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        return data

    def test_tool_calls(self):
        r = json.loads(self.post(self.body()))["choices"][0]
        self.assertEqual(r["finish_reason"], "tool_calls")
        self.assertEqual(r["message"]["content"], "Sure. ")
        call = r["message"]["tool_calls"][0]
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual((call["type"], call["function"]["name"]), ("function", "light"))
        self.assertEqual(json.loads(call["function"]["arguments"]), {"name": "desk", "level": 30})
        sent = self.told()[-1]
        self.assertIn("<|tool>declaration:light{", sent["text"])
        self.assertNotIn("choices", sent)       # auto: written freely
        self.assertEqual(len([x for x in self.told() if "text" in x]), 1)

    def test_a_wrong_call_is_handed_over_as_written(self):
        ask = {"messages": [{"role": "user", "content": "BADCALL"}], "tools": [LIGHT]}
        for stream in (False, True):
            before = len([x for x in self.told() if "text" in x])
            data = self.post(dict(ask, stream=stream))
            self.assertEqual(len([x for x in self.told() if "text" in x]), before + 1)    # asked once
            if stream:
                chunks = [json.loads(x[6:]) for x in data.split("\n\n") if x.startswith("data: {")]
                deltas = [c["choices"][0]["delta"] for c in chunks]
                args = "".join(d["tool_calls"][0]["function"].get("arguments", "") for d in deltas if "tool_calls" in d)
                content = "".join(d.get("content", "") for d in deltas)
            else:
                message = json.loads(data)["choices"][0]["message"]
                args, content = message["tool_calls"][0]["function"]["arguments"], message["content"]
            self.assertEqual((json.loads(args), content), ({"level": 999}, "Ok. "))

    def test_a_tool_nobody_offered_is_passed_on(self):
        text = 'Let me look. <|tool_call>call:web_search{query:%s}<tool_call|>'
        for q in ('"news"', '<|"|>news<|"|>'):
            calls = server.Calls({"light"})
            shown = calls.feed(text % q)
            plain, found = calls.end()
            self.assertEqual(shown + plain, "Let me look. ")
            self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in found],
                             [("web_search", {"query": "news"})])
        calls = server.Calls({"light"})
        calls.feed(text.split("}")[0] % '"news"')       # cut off: stays text
        self.assertEqual(calls.end(), ('<|tool_call>call:web_search{query:"news"', []))

    def test_tool_calls_streamed(self):
        data = self.post(self.body(stream=True, tool_choice="required"))
        chunks = [json.loads(x[6:]) for x in data.split("\n\n") if x.startswith("data: {")]
        deltas = [c["choices"][0]["delta"] for c in chunks]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "Sure. ")
        parts = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
        self.assertEqual((parts[0]["index"], parts[0]["function"]["name"]), (0, "light"))
        self.assertEqual(json.loads("".join(p["function"]["arguments"] for p in parts))["level"], 30)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(self.told()[-1]["choices"]), 1)

    def test_choices_sent(self):
        other = tool("other", {})
        self.post(self.body(tools=[LIGHT, other], tool_choice={"type": "function", "function": {"name": "other"}}))
        self.assertEqual(len(self.told()[-1]["choices"]), 1)
        self.post(self.body(tool_choice="none"))
        self.assertNotIn("choices", self.told()[-1])
        self.assertNotIn("<|tool>", self.told()[-1]["text"])
        hard = tool("hard", {"a": {"type": "object"}})
        self.post(self.body(tools=[hard]))              # auto: written freely
        self.assertNotIn("choices", self.told()[-1])
        port = self.server(server.Api)
        status, data = self.request(port, "/v1/chat/completions", self.body(tools=[hard], tool_choice="required"))
        self.assertEqual(status, 400)
        self.assertIn("not supported", data)
        schema = {"type": "json_schema", "json_schema": {"name": "a", "schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}}}
        self.post({"messages": [{"role": "user", "content": "hi"}], "response_format": schema})
        self.assertEqual(self.told()[-1]["choices"], [[{"text": '{"ok": '}, {"one_of": ["true", "false"]},
                                                       {"text": "}"}]])

    def test_confirm_after_an_action(self):
        call = {"id": "1", "type": "function", "function": {"name": "light", "arguments": '{"name": "desk"}'}}

        def say(result, stream):
            data = self.post({"tools": [LIGHT], "stream": stream, "messages": [
                {"role": "user", "content": "QUIET zet de lamp aan"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "1", "content": result}]})
            if not stream:
                return json.loads(data)["choices"][0]["message"]["content"]
            chunks = [json.loads(x[6:]) for x in data.split("\n\n") if x.startswith("data: {")]
            return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])

        for stream in (False, True):
            self.assertEqual(say('{"success": true}', stream), "Done.")
            self.assertEqual(say('{"error": "not found"}', stream), "")
        with open(self.app.settings.options_file, "w") as f:
            json.dump({"short_answer": "Klaar."}, f)
        self.assertEqual(say('{"success": true}', False), "Klaar.")
        self.app.settings.set({"short_answer": " باشه "})
        self.assertEqual(say('{"success": true}', True), "باشه")
        for bad in (5, None, "a\nb", "x" * 101):
            with self.assertRaises(ValueError):
                self.app.settings.set({"short_answer": bad})
        for off in ({"short_answer": ""}, {"confirm_actions": False}):     # the second: from 0.2.2
            if os.path.exists(self.app.settings.saved_file):
                os.remove(self.app.settings.saved_file)
            with open(self.app.settings.options_file, "w") as f:
                json.dump(off, f)
            for stream in (False, True):
                self.assertEqual(say('{"success": true}', stream), "")

    def stops(self):
        return [x for x in self.told() if x.get("cmd") == "stop"]

    def leave(self, stream):
        port = self.server(server.Api)
        body = json.dumps({"messages": [{"role": "user", "content": "LONG"}], "stream": stream})
        c = socket.create_connection(("127.0.0.1", port))
        c.sendall(("POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\n"
                   "Content-Length: %d\r\n\r\n%s" % (len(body), body)).encode())
        self.wait(lambda: self.app.engine.status()["state"] == "busy")
        if stream:
            self.assertTrue(c.recv(100))
        c.close()
        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        self.assertEqual(len(self.stops()), 1)
        self.assertLess(self.app.log[-1]["written"], 200)
        self.assertEqual(json.loads(self.post(self.body()))["choices"][0]["finish_reason"], "tool_calls")

    def test_stop_when_a_stream_is_left(self):
        self.leave(True)

    def test_stop_when_a_waiting_client_leaves(self):
        self.leave(False)

    def test_stop_from_the_chat_box_and_queued_request(self):
        first = self.app.engine.submit({"text": "LONG", "max": 5})
        second = self.app.engine.submit({"text": "never", "max": 5})
        self.wait(lambda: self.app.engine.current is first)
        self.app.engine.cancel(second)          # not started yet: never sent
        self.app.engine.cancel(first)
        self.assertEqual(list(self.app.engine.follow(second)), [("error", "Stopped.")])
        self.assertEqual(list(self.app.engine.follow(first))[-1][0], "done")
        self.assertEqual([x["text"] for x in self.told() if "text" in x], ["LONG"])
        self.assertEqual(self.stops(), [{"cmd": "stop", "id": first.fields["id"]}])


class ThoughtsTest(unittest.TestCase):
    """The split of the model's text into thoughts and answer."""

    def split(self, pieces, inside=False, calls=True):
        t = server.Thoughts(inside, calls)
        got = [t.feed(p) for p in pieces] + [t.feed("", True)]
        return "".join(a for a, _ in got), "".join(b for _, b in got)

    def test_whole_and_in_pieces(self):
        o, c = chat.THOUGHT, chat.THOUGHT_END
        call = "<|tool_call>call:light{}<tool_call|>"
        for text, inside, want in (
                ("Hello <b> there <", False, ("", "Hello <b> there <")),
                (o + "a\nb\n" + c + "\n\nHi\n", False, ("a\nb", "Hi\n")),
                ("a\n" + c + "Hi", True, ("a", "Hi")),
                (c + "Hi", True, ("", "Hi")),
                (o + c + "Hi", False, ("", "Hi")),
                (o + "a\n" + c + o + "b\n" + c + "Hi", False, ("a\nb", "Hi")),
                ("One." + o + "a" + c + "\nTwo.", False, ("a", "One.\nTwo.")),
                ("a\n" + call, True, ("a", call)),
                (o + "a" + call, False, ("a", call)),
                (o + "half a thought\n", False, ("half a thought\n", "")),
                ("stray" + c + " end", False, ("", "stray end")),
                ("<|channel>thought\n" + "a" + c + "b", True, ("a", "b"))):
            for pieces in ([text], list(text), [text[i:i + 3] for i in range(0, len(text), 3)]):
                self.assertEqual(self.split(pieces, inside), want, (text, pieces))

    def test_without_tools_a_call_in_a_thought_is_thought(self):
        self.assertEqual(self.split(["<|tool_call>x"], True, False), ("<|tool_call>x", ""))

    def test_text_is_not_held_longer_than_needed(self):
        t = server.Thoughts(True)
        self.assertEqual(t.feed("a b\n"), ("a b", ""))
        self.assertEqual(t.feed("c <ch"), ("\nc ", ""))
        self.assertEqual(t.feed("x"), ("<chx", ""))


class ThinkingTest(EngineBase):
    def post(self, text="THINK", **more):
        status, data = self.ask(text, **more)
        self.assertEqual(status, 200, data)
        return data

    def message(self, text="THINK", **more):
        return json.loads(self.post(text, **more))["choices"][0]

    def streamed(self, text="THINK", **more):
        data = self.post(text, stream=True, stream_options={"include_usage": True}, **more)
        chunks = [json.loads(x[6:]) for x in data.split("\n\n") if x.startswith("data: {")]
        deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
        finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1]
        return deltas, finish, chunks[-1]["usage"]

    def sent(self):
        return [x for x in self.told() if "text" in x][-1]

    def after_tool(self, question="THINK", **more):
        call = {"id": "1", "type": "function", "function": {"name": "light", "arguments": '{"name": "desk"}'}}
        body = dict({"tools": [LIGHT], "messages": [
            {"role": "user", "content": question}, {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "1", "content": '{"success": true}'}]}, **more)
        status, data = self.request(self.server(server.Api), "/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        return data

    def thinks(self):
        return self.app.settings.get()["think"]

    def test_every_model_has_its_switch(self):
        every = {m: True for m in catalog.MODELS}
        self.assertEqual(self.thinks(), every)
        port = self.server(server.Dashboard)
        post = lambda body: self.request(port, "/api/settings", body, {"X-Small-Moe": "1"})[0]
        self.assertEqual(post({"think": {"ling-3-tiny": False}}), 200)
        self.assertEqual(self.thinks(), dict(every, **{"ling-3-tiny": False}))
        self.assertEqual(post({"think": {"gemma-4-e4b": False}}), 200)
        off = dict(every, **{"ling-3-tiny": False, "gemma-4-e4b": False})
        self.assertEqual(self.thinks(), off)
        self.app.settings.set({"reserve_mb": 900})          # other changes keep them
        self.app.settings.set({"model": "gemma-4-e4b"})
        self.app.settings.set({"word_list": "all"})
        with open(self.app.settings.options_file, "w") as f:
            json.dump({"reserve_mb": 800, "think": {"gemma-4-e2b": False}}, f)      # not from there
        self.assertEqual(self.thinks(), off)
        for bad in ({}, [], "no", True, {"ling-3-tiny": 1}, {"ling-3-tiny": None}, {"other": True},
                    {"ling-3-tiny": True, "other": True}):
            self.assertEqual(post({"think": bad}), 400, bad)
        self.assertEqual(post({"thinking": True}), 400)     # the old switch for all is gone
        self.assertEqual(self.thinks(), off)
        self.assertNotIn("thinking", self.app.settings.get())
        shown = self.app.state()["models"]["all"]
        self.assertEqual({m: x["thinks"] for m, x in shown.items()}, off)
        for name in ("config.yaml", os.path.join("translations", "en.yaml")):
            with open(os.path.join(HERE, "..", "small_moe", name)) as f:
                self.assertNotIn("\n  thinking:", f.read())

    def test_the_old_switch_is_taken_over_once(self):
        saved = self.app.settings.saved_file
        for on in (False, True):
            old = {"options": {"reserve_mb": 700, "thinking": True}, "word_list": "latin",
                   "values": {"reserve_mb": 900, "read_cores": 2, "write_cores": 3, "thinking": on},
                   "model": "gemma-4-e4b", "model_option": "gemma-4-e2b"}
            with open(saved, "w") as f:
                json.dump(old, f)
            again = state.settings.Settings(os.path.dirname(saved))
            again.take_over()
            now = again.get()
            self.assertEqual(now["think"], {m: on for m in catalog.MODELS})
            self.assertEqual((now["reserve_mb"], now["read_cores"], now["write_cores"], now["word_list"], now["model"]),
                             (900, 2, 3, "latin", "gemma-4-e4b"))
            again.set({"think": {"ling-3-tiny": not on}})
            again.take_over()               # the next start of the app
            self.assertEqual(again.get()["think"], dict({m: on for m in catalog.MODELS}, **{"ling-3-tiny": not on}))
            with open(saved) as f:
                self.assertNotIn("thinking", f.read())

    def test_the_model_list_says_how_it_thinks(self):
        port = self.server(server.Api)
        for on in (True, False):
            self.app.settings.set({"think": {"gemma-4-e2b": on}})
            rows = json.loads(self.request(port, "/v1/models", None)[1])["data"]
            row = next(r for r in rows if r["id"] == "gemma-4-e2b")
            self.assertEqual(row["reasoning"], {"mandatory": False, "default_enabled": on,
                                                "supported_efforts": ["medium", "none"], "default_effort": "medium"})
            for word in row["reasoning"]["supported_efforts"]:      # the words it names are understood
                self.post(reasoning_effort=word)
                self.assertEqual("<|think|>" in self.sent()["text"], word != "none")

    def test_who_decided_about_thinking(self):
        lines = []
        with mock.patch.object(state, "report", lambda kind, n: lines.append((kind, n))):
            for setting in (True, False):
                self.app.settings.set({"think": {"gemma-4-e2b": setting, "gemma-4-e4b": not setting}})
                for more, want in (({}, "%s, setting" % ("on" if setting else "off")),
                                   ({"reasoning_effort": "low"}, "on, asked"),
                                   ({"reasoning": {"enabled": False}}, "off, asked")):
                    count = len(lines)
                    self.post(**more)
                    self.wait(lambda: len(lines) > count)
                    self.assertEqual(lines[-1][1]["think"], want, more)
                    self.assertEqual(self.app.log[-1]["think"], want)
                    self.assertEqual("<|think|>" in self.sent()["text"], want.startswith("on"))
        port = self.server(server.Dashboard)
        for more, want in (({}, "off, setting"), ({"think": True}, "on, asked")):    # the chat box's switch
            body = dict({"messages": [{"role": "user", "content": "hi"}]}, **more)
            count = len(self.app.log)
            self.assertEqual(self.request(port, "/api/chat", body, {"X-Small-Moe": "1"})[0], 200)
            self.wait(lambda: len(self.app.log) > count)
            self.assertEqual(self.app.log[-1]["think"], want)

    def test_request_fields(self):
        def check(more, want, setting=True):
            self.app.settings.set({"think": {"gemma-4-e2b": setting}})
            self.post("hi", **more)
            sent = self.sent()
            self.assertEqual("<|think|>" in sent["text"], want, more)
            self.assertEqual(sent["max"], 4096 if want else 1024, more)
            self.assertNotIn("think", sent)         # no limit for thoughts

        check({}, True)
        check({}, False, False)
        for word in ("none", "minimal"):
            check({"reasoning_effort": word}, False)
            check({"reasoning": {"effort": word}}, False)
        for word in ("low", "medium", "high", "xhigh", "max"):
            check({"reasoning_effort": word}, True, False)
            check({"reasoning": {"effort": word}}, True, False)
        for on in (True, False):
            check({"reasoning": {"enabled": on}}, on, not on)
            check({"chat_template_kwargs": {"enable_thinking": on}}, on, not on)
        # the order: reasoning_effort, reasoning, chat_template_kwargs
        off = {"chat_template_kwargs": {"enable_thinking": False}}
        check(dict(off, reasoning_effort="high"), True)
        check(dict(off, reasoning={"enabled": True}), True)
        check({"reasoning_effort": "none", "reasoning": {"enabled": True}}, False)
        for unknown in ({"reasoning_effort": "huge"}, {"reasoning_effort": []}, {"reasoning": "no"},
                        {"reasoning": {"effort": {}, "enabled": 0}}, {"chat_template_kwargs": []},
                        {"chat_template_kwargs": {"enable_thinking": "false"}}):
            check(unknown, True)
            check(unknown, False, False)

    def test_the_engine_is_told_where_the_beginning_ends(self):
        messages = [{"role": "system", "content": "Be brief. ü"}, {"role": "user", "content": "hi"}]
        self.post(messages=messages)
        sent = self.sent()
        head = chat.beginning(messages, [], True)
        self.assertEqual(sent["text"].encode()[:sent["mark"]].decode(), head)
        self.post()                         # neither system text nor tools: nothing to keep
        self.assertNotIn("mark", self.sent())

    def test_only_max_tokens_ends_an_answer(self):
        for limit in (1, 100, 5000):
            self.post("hi", max_tokens=limit)
            self.assertEqual(self.sent()["max"], limit)
            self.assertNotIn("think", self.sent())
        self.app.settings.set({"context": 2048})
        self.post("hi")
        self.assertEqual(self.sent()["max"], 2048)

    def test_a_form_has_no_thought(self):
        closed = chat.THOUGHT + chat.THOUGHT_END
        schema = {"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"ok": {"type": "boolean"}}}}}
        for more in ({"response_format": schema}, {"tools": [LIGHT], "tool_choice": "required"}):
            self.post("THINK", **more)
            sent = self.sent()
            self.assertTrue(sent["text"].endswith("<|turn>model\n" + closed), sent["text"])
            self.assertIn("<|think|>", sent["text"])        # the start stays the same
            self.assertNotIn("think", sent)
        self.after_tool(tool_choice="required")             # the prompt has opened the thought
        text = self.sent()["text"]
        self.assertTrue(text.endswith("<tool_response|>" + closed), text)
        self.assertEqual(text.count("<|channel>"), 1)
        self.post("hi", response_format=schema, reasoning_effort="none")
        self.assertNotIn("<|channel>", self.sent()["text"])

    def test_answer_usage_and_log(self):
        for text in ("THINK", "THINK LETTERS"):
            r = json.loads(self.post(text))
            message = r["choices"][0]["message"]
            self.assertEqual(message, {"role": "assistant", "content": "Hello there سلام",
                                       "reasoning_content": "Let me see."})
            n = r["usage"]["completion_tokens_details"]["reasoning_tokens"]
            self.assertEqual(n, 5 if text == "THINK" else len("thought\nLet me see.\n") + 1)
            self.assertEqual(self.app.log[-1]["thought"], n)
            deltas, finish, usage = self.streamed(text)
            self.assertEqual("".join(d.get("content", "") for d in deltas), "Hello there سلام")
            self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "Let me see.")
            self.assertEqual((finish, usage["completion_tokens_details"]), ("stop", {"reasoning_tokens": n}))
            kinds = [k for d in deltas for k in d if k in ("content", "reasoning_content") and d[k]]
            self.assertEqual(kinds, sorted(kinds, reverse=True))      # thoughts first
        r = json.loads(self.post("hi"))
        self.assertNotIn("reasoning_content", r["choices"][0]["message"])
        self.assertNotIn("completion_tokens_details", r["usage"])
        self.assertEqual(self.app.log[-1]["thought"], 0)
        self.assertNotIn("reasoning_content", self.message(include_reasoning=False)["message"])
        deltas, _, _ = self.streamed(include_reasoning=False)
        self.assertFalse(any("reasoning_content" in d for d in deltas))

    def test_tool_call_after_and_inside_a_thought(self):
        for text in ("THINK CALL", "THINK CALL NOCLOSE", "THINK CALL NOCLOSE LETTERS"):
            r = self.message(text, tools=[LIGHT])
            self.assertEqual(r["finish_reason"], "tool_calls", text)
            # what was written before the call of an unclosed thought belongs to the thought
            content, thought = (None, "Let me see.Sure. ") if "NOCLOSE" in text else ("Sure. ", "Let me see.")
            self.assertEqual((r["message"]["content"], r["message"]["reasoning_content"]),
                             (content, thought), text)
            self.assertEqual(json.loads(r["message"]["tool_calls"][0]["function"]["arguments"]),
                             {"name": "desk", "level": 30})
            deltas, finish, _ = self.streamed(text, tools=[LIGHT])
            self.assertEqual(("".join(d.get("content", "") for d in deltas), finish), (content or "", "tool_calls"))

    def test_confirm_after_a_thought(self):
        for text in ("THINK QUIET", "THINK QUIET LETTERS"):
            message = json.loads(self.after_tool(text))["choices"][0]["message"]
            self.assertTrue(self.sent()["text"].endswith(chat.THOUGHT))
            self.assertEqual((message["content"], message["reasoning_content"]), ("Done.", "Let me see."))
            data = self.after_tool(text, stream=True)
            chunks = [json.loads(x[6:]) for x in data.split("\n\n") if x.startswith("data: {")]
            deltas = [c["choices"][0]["delta"] for c in chunks]
            self.assertEqual("".join(d.get("content", "") for d in deltas), "Done.")
            self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "Let me see.")

    def test_limit_inside_a_thought(self):
        r = self.message(max_tokens=3)
        self.assertEqual((r["finish_reason"], r["message"]["content"], r["message"]["reasoning_content"]),
                         ("length", "", "Let me"))
        deltas, finish, _ = self.streamed(max_tokens=3)
        self.assertEqual(("".join(d.get("content", "") for d in deltas), finish), ("", "length"))
        message = json.loads(self.after_tool("THINK QUIET", max_tokens=1))["choices"][0]
        self.assertEqual((message["finish_reason"], message["message"]["content"]), ("length", ""))

    def test_model_list(self):
        about = json.loads(self.request(self.server(server.Api), "/v1/models", None)[1])["data"][0]
        for name in ("reasoning", "reasoning_effort", "include_reasoning"):
            self.assertIn(name, about["supported_parameters"])

    def test_chat_box(self):
        port = self.server(server.Dashboard)

        def lines(**more):
            body = dict({"messages": [{"role": "user", "content": "THINK LETTERS"}]}, **more)
            data = self.request(port, "/api/chat", body, {"X-Small-Moe": "1"})[1]
            return [json.loads(x) for x in data.splitlines()]

        got = lines(reasoning_effort="none")            # the dashboard follows the model's switch
        self.assertEqual("".join(x.get("thought", "") for x in got), "Let me see.")
        self.assertEqual("".join(x.get("text", "") for x in got), "Hello there سلام")
        self.assertIn("done", got[-1])
        self.assertIn("<|think|>", self.sent()["text"])
        self.app.settings.set({"think": {"gemma-4-e2b": False}})
        lines()
        self.assertNotIn("<|think|>", self.sent()["text"])


def list_tool(mark="", size=2000):
    return {"type": "function", "function": {"name": "light", "description": mark + "x" * size,
                                             "parameters": {"type": "object", "properties": {}}}}


class KeeperTest(unittest.TestCase):
    """When a tool list is loaded and saved (keeper.py), without an engine."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.now, self.on, self.room, self.model = 10000.0, True, "working", ["a"]

    def tearDown(self):
        shutil.rmtree(self.dir)

    def keeper(self):
        return keeper.Keeper(self.dir, lambda: self.model, lambda: self.on, lambda: self.room,
                             lambda: self.now)

    def save(self, k, text, words=4000):
        k.seen(text)
        self.assertEqual(k.due(), text)
        with open(k.part, "wb") as f:       # what the engine does
            f.write(b"s" * 100)
        k.wrote(text, words)

    A = "a" * 8000 + "A" * 8000
    B = "b" * 16000

    def test_saved_once_and_at_most_every_half_hour(self):
        k = self.keeper()
        self.save(k, self.A)
        self.assertEqual(sorted(os.listdir(self.dir)), ["toollist.json", "toollist.state"])
        self.assertEqual(os.stat(k.state).st_mode & 0o777, 0o600)
        k.seen(self.A)
        self.assertIsNone(k.due())                  # the same beginning: not again
        k.seen(self.B)
        self.assertIsNone(k.due())                  # another one, too soon
        self.now += keeper.BETWEEN
        self.assertEqual(k.due(), self.B)
        self.assertIsNone(self.keeper().due())      # after a restart: the file is good

    def test_load_only_when_it_helps(self):
        k = self.keeper()
        self.save(k, self.A)
        k = self.keeper()
        self.assertEqual(k.in_file(), (4000, 4000))
        self.assertEqual(k.wanted_load(k.in_file()), k.state)       # the engine holds nothing
        found = k.in_file(self.A + "question")
        self.assertEqual(k.wanted_load(found, 0), k.state)
        self.assertIsNone(k.wanted_load(found, 4000))               # held already
        self.assertIsNone(k.wanted_load(found, 4001 - keeper.GAIN))  # too little to gain
        self.assertEqual(k.wanted_load(found, 4000 - keeper.GAIN), k.state)
        self.assertIsNone(k.wanted_load(k.in_file("another chat")))
        # the common part of two beginnings helps only if the engine can go back that far
        self.assertEqual(k.in_file(self.A[:12000] + "changed"), (3000, 3000))    # 1000 words back
        self.assertEqual(k.in_file(self.A[:6000] + "changed"), (0, 1500))        # 2500 back: too far
        k.loaded(False)                                             # broken: made again
        self.assertIsNone(k.in_file())

    def test_beginning_that_always_changes(self):
        k = self.keeper()
        self.save(k, self.A)
        for i in range(keeper.CHANGING):
            self.now += keeper.BETWEEN
            k.seen("%d %s" % (i, self.B))
        self.assertIsNone(k.due())
        self.assertEqual(k.status()["problem"], keeper.CHANGES)
        k.seen("%d %s" % (0, self.B))               # one comes back: it goes on
        self.assertEqual(k.status()["problem"], "")
        self.assertIsNotNone(k.due())
        k = self.keeper()                           # two that take turns are not "always changing"
        for i in range(20):
            k.seen(self.A if i % 2 else self.B)
        self.assertEqual(k.status()["problem"], "")

    def test_new_model_or_engine_memory_danger_and_setting(self):
        k = self.keeper()
        self.save(k, self.A)
        self.model = ["b"]
        k = self.keeper()
        self.assertFalse(k.valid())
        self.assertIsNone(k.in_file())
        self.assertEqual(k.due(), self.A)           # warm-up, although it was written just now
        self.model = ["a"]
        self.room = "danger"
        self.assertIsNone(k.in_file())
        self.assertIsNone(k.due())
        self.room = "working"
        with open(k.state, "ab") as f:
            f.write(b"x")                           # not the size that was noted
        self.assertIsNone(k.in_file())
        self.on = False
        self.assertIsNone(k.due())
        self.assertEqual(os.listdir(self.dir), [])

    def test_short_lists(self):
        k = self.keeper()
        k.seen("short")
        self.assertIsNone(k.due())
        self.save(k, self.A, words=keeper.GAIN - 1)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertIsNone(k.due())


class KeptListTest(EngineBase):
    """The tool list file with the fake engine."""

    def setUp(self):
        super().setUp()
        self.app.engine.settle = 0.1

    def use(self, mark="", question="hi"):
        status, data = self.request(self.server(server.Api), "/v1/chat/completions", {
            "messages": [{"role": "user", "content": question}], "tools": [list_tool(mark)]})
        self.assertEqual(status, 200, data)

    def saved(self):
        return self.app.keeper.note is not None and self.app.keeper.valid()

    def since(self, n=0):
        """What the engine was told: "load", "save", or the text's last words."""
        return [x.get("cmd") or x.get("max") for x in self.told()[n:] if "cmd" in x or "text" in x]

    def restart(self, between=lambda: None):
        self.app.engine.close()
        between()
        n = len(self.told())
        self.app = state.App(self.dir, sme=FAKE, files={D: self.files}, pauses=(0.05, 0.1))
        self.app.engine.settle = 0.1
        self.app.engine.start()
        return n

    def test_save_load_after_restart_and_after_another_chat(self):
        self.use()
        self.wait(self.saved)
        read, save = self.told()[-2:]
        head = chat.beginning([{"role": "user", "content": "hi"}], [list_tool()], True)
        self.assertEqual((read["text"], read["max"], save["cmd"]), (head, 1, "save"))
        self.assertEqual(save["file"], self.app.keeper.part)
        self.assertFalse(os.path.exists(self.app.keeper.part))
        self.assertGreater(self.app.state()["toollist"]["words"], 300)
        self.assertEqual(len(self.app.log), 1)          # the app's own reading is not listed

        n = self.restart()
        self.wait(lambda: "load" in self.since(n))      # at the start, before any request
        m = len(self.told())
        self.use()
        time.sleep(0.4)
        self.assertEqual(self.since(m), [4096])         # held already: no load, no new save

        self.chat("x")                                  # the second chat: the list stays
        m = len(self.told())
        self.use()
        time.sleep(0.4)
        self.assertEqual(self.since(m), [4096])

        self.chat("FORGET")                             # the engine lost it
        m = len(self.told())
        self.use()
        time.sleep(0.4)
        self.assertEqual(self.since(m), ["load", 4096])

    def chat(self, text):
        list(self.app.engine.follow(self.app.ask({"messages": [{"role": "user", "content": text}]},
                                                 "chat").job))

    def starts(self):
        """The "start" numbers of the answer lines printed while the block runs."""
        lines = []

        def report(kind, numbers):
            if kind == "answer":
                lines.append(numbers.get("start"))
        return mock.patch.object(state, "report", report), lines

    def test_answer_line_says_why_a_start_was_slow(self):
        self.use()
        self.wait(self.saved)
        words = self.app.keeper.note["words"]
        patch, lines = self.starts()
        with patch:
            self.use()
            self.chat("FORGET")
            self.use()
            self.wait(lambda: len(lines) == 3)
        held, chatted, loaded = lines
        self.assertEqual(sorted(held), ["common", "file", "file_common", "held", "loaded"])
        self.assertTrue(held["held"] >= words - 1 and not held["loaded"], held)
        self.assertEqual((held["file"], held["file_common"]), (words, words))
        self.assertLess(chatted["file"], keeper.GAIN)
        self.assertEqual((loaded["held"], loaded["common"], loaded["file"], loaded["loaded"]),
                         (0, 0, words, True))
        self.assertTrue(all(type(v) in (int, bool) for d in lines for v in d.values()), lines)
        # without a file
        self.app.keeper.delete()
        self.app.engine.settle = 60
        patch, lines = self.starts()
        with patch:
            self.chat("hello")
            self.wait(lambda: lines)
        self.assertEqual((lines[0]["file"], lines[0]["file_common"], lines[0]["loaded"]), (-1, -1, False))

    def test_engine_that_cannot_say_what_it_holds(self):
        self.use()
        self.wait(self.saved)
        self.chat("FORGET")
        self.app.engine.settle = 60
        m = len(self.told())
        patch, lines = self.starts()
        with patch:
            self.use(question="NOHELD")
            self.wait(lambda: lines)
        self.assertEqual(self.since(m), [4096])         # answered, nothing loaded
        self.assertEqual((lines[0]["held"], lines[0]["common"], lines[0]["loaded"]), (-1, -1, False))

    def test_warm_up_for_a_new_engine_stops_for_a_request(self):
        self.use("SLOWLIST")
        self.wait(lambda: self.app.keeper.reading)
        self.app.engine.settle = 60
        start = time.monotonic()
        self.use("SLOWLIST", "second")
        self.assertLess(time.monotonic() - start, 2)    # did not wait for the reading
        self.assertTrue(self.stops())
        self.assertFalse(self.saved())
        self.app.engine.settle = 0.1
        self.wait(self.saved)
        # "another model": the file is out of date
        n = self.restart(lambda: os.utime(self.app.converter.out, ns=(1, 1)))
        self.wait(self.saved)
        self.assertEqual(self.since(n), [1, "save"])

    def stops(self):
        return [x for x in self.told() if x.get("cmd") == "stop"]

    def test_danger_setting_and_delete(self):
        self.app.memory_state = "danger"
        self.app.keeper.seen("<|tool>" + "y" * 2000)
        time.sleep(0.5)
        self.assertNotIn("save", self.since())
        self.app.memory_state = "working"
        self.wait(self.saved)
        self.app.remove_model(D)
        self.assertFalse([f for f in os.listdir(self.dir) if f.startswith("toollist")])
        with open(os.path.join(HERE, "..", "small_moe", "config.yaml")) as f:
            self.assertIn('- "toollist.*"', f.read())

    def test_setting_off(self):
        with open(self.app.settings.options_file, "w") as f:
            json.dump({"keep_tool_list": False}, f)
        self.use()
        time.sleep(0.5)
        self.assertNotIn("save", self.since())
        self.assertFalse(os.path.exists(self.app.keeper.state))


class CoreTestTest(EngineBase):
    """"Find the fastest" with the fake engine, whose speeds are fixed."""

    def setUp(self):
        super().setUp()
        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        self.lines = []
        self.app.coretest.report = lambda kind, numbers: self.lines.append((kind, numbers))

    def runs(self):
        return [x for x in self.told() if "text" in x]

    def finish(self):
        self.wait(lambda: not self.app.coretest.running)
        return self.app.coretest.status()

    def test_order_average_use_and_log(self):
        self.app.set_settings({"read_cores": 2, "write_cores": 3})
        self.assertTrue(self.app.start_cores())
        status = self.finish()
        self.assertEqual(status["problem"], "")
        sent = self.runs()[1:]                              # the first one only loads the model
        kinds = [("read", x["try"]["read_cap"]) if x["max"] == 1 else ("write", x["try"]["cap"]) for x in sent]
        self.assertEqual(kinds, [("read", c) for c in (1, 2, 3, 4)] + [("write", c) for c in (1, 2, 3, 4, 0)]
                         + [("write", c) for c in (0, 4, 3, 2, 1)] + [("read", c) for c in (4, 3, 2, 1)])
        self.assertEqual({(x["temp"], x["try"]["guess"]) for x in sent}, {(0, coretest.GUESS)})
        texts = [x["text"] for x in sent if x["max"] == 1]
        self.assertEqual(len(set(texts)), 8)                # never the same text, so nothing is reused
        self.assertEqual({len(x.split()) for x in texts}, {len(texts[0].split())})
        self.assertEqual(len({x["text"] for x in sent if x["max"] > 1}), 1)
        result = status["result"]
        self.assertEqual([(r["cores"], r["rate"], r["best"], r["runs"]) for r in result["write"]],
                         [(1, 5.0, False, None), (2, 10.0, True, None), (3, 9.0, False, None),
                          (4, 8.0, False, None), (0, 9.9, False, None)])
        self.assertEqual([r["rate"] for r in result["read"]], [40.0, 70.0, 90.0, 100.0])
        # 10 is not 3 % better than Auto's 9.9, and 4 cores are what Auto reads with
        self.assertEqual(result["use"], {"read": 0, "write": 0})
        self.assertEqual(len(result["notes"]), 2)
        self.assertEqual(self.lines, [("cores", {
            "read": {"1": 40.0, "2": 70.0, "3": 90.0, "4": 100.0},
            "write": {"1": 5.0, "2": 10.0, "3": 9.0, "4": 8.0, "0": 9.9}, "use_read": 0, "use_write": 0})])
        self.assertEqual(len(self.app.log), 0)              # not in the request log
        self.assertEqual(self.app.settings.get()["read_cores"], 2)      # nothing changed by itself
        self.assertEqual(self.ask("hi")[0], 200)            # and the engine gets the user's cores again
        self.assertEqual(self.told()[-1]["try"], {"cap": 3, "read_cap": 2, "guess": -1, "debug": 0})

    def test_table_apart_and_use_these(self):
        runs = {("read", c): [v, v] for c, v in zip((1, 2, 3, 4), (10, 30, 20, 25))}
        runs.update({("write", c): [v, v * 1.2 if c == 3 else v] for c, v in zip((1, 2, 3, 4, 0), (5, 6, 9, 7, 8))})
        table = coretest.summary(runs)
        self.assertEqual(table["use"], {"read": 2, "write": 3})
        self.assertEqual(table["notes"], [])
        self.assertEqual([r["runs"] for r in table["write"]], [None, None, [9.0, 10.8], None, None])
        self.assertIsNone(coretest.summary({("read", 1): [1.0]}))
        with self.assertRaises(ValueError):
            self.app.use_cores()                            # no test yet
        self.app.coretest.result = table
        port = self.server(server.Dashboard)
        status, data = self.request(port, "/api/cores/use", {}, {"X-Small-Moe": "1"})
        self.assertEqual(status, 200, data)
        s = self.app.settings.get()
        self.assertEqual((s["read_cores"], s["write_cores"]), (2, 3))
        self.assertEqual(self.ask("hi")[0], 200)
        self.assertEqual(self.told()[-1]["try"], {"cap": 3, "read_cap": 2, "guess": -1, "debug": 0})

    def test_refused_while_an_answer_runs(self):
        job = self.app.engine.submit({"text": "LONG", "max": 5})
        self.wait(lambda: self.app.engine.status()["state"] == "busy")
        port = self.server(server.Dashboard)
        status, data = self.request(port, "/api/cores/test", {}, {"X-Small-Moe": "1"})
        self.assertEqual(status, 400)
        self.assertIn("answer is running", data)
        self.app.engine.cancel(job)
        self.assertFalse(self.app.coretest.running)

    def test_a_question_stops_it(self):
        with mock.patch.object(coretest, "WRITE_PROMPT", "LONG"):
            self.app.start_cores()
            self.wait(lambda: len(self.runs()) == 1)
            self.assertEqual(self.ask("hi")[0], 200)
            status = self.finish()
        self.assertIn("question", status["problem"])
        self.assertIsNone(status["result"])
        self.assertEqual([x["text"].split("<|turn>user\n")[1][:4] for x in self.runs()], ["LONG", "hi<t"])
        self.assertEqual(self.runs()[-1]["try"], {"cap": 0, "read_cap": 0, "guess": -1, "debug": 0})
        self.assertIn("stop", [x.get("cmd") for x in self.told()])
        self.assertEqual(self.lines, [])

    def test_time_runs_out_after_the_first_round(self):
        halfway = len(coretest.order()) // 2
        real = self.app.coretest._ask
        count = []

        def ask(*args):
            count.append(1)
            if len(count) > halfway + 1:            # the first one only loads the model
                self.app.coretest.halt = coretest.TOO_LONG
                return None
            return real(*args)

        with mock.patch.object(self.app.coretest, "_ask", ask):
            self.app.start_cores()
            status = self.finish()
        self.assertIn("too long", status["problem"])
        self.assertEqual(status["result"]["read"][3]["rate"], 100.0)

    def test_failure_and_time_limit(self):
        with mock.patch.object(coretest, "WRITE_PROMPT", "FAIL"):
            self.app.start_cores()
            self.assertIn("failed", self.finish()["problem"])
        with mock.patch.object(coretest, "WRITE_PROMPT", "LONG"), mock.patch.object(coretest, "LOAD_LIMIT", 0.3):
            self.app.start_cores()
            self.assertIn("too long", self.finish()["problem"])
        self.assertEqual(self.ask("hi")[0], 200)
        self.assertEqual(self.told()[-1]["try"], {"cap": 0, "read_cap": 0, "guess": -1, "debug": 0})


class OldThreadsTest(unittest.TestCase):
    """The setting "threads" of 0.2.1 becomes both core settings."""

    def settings(self, options, saved=None):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        for name, value in (("options.json", options), ("settings.json", saved)):
            if value is not None:
                with open(os.path.join(folder, name), "w") as f:
                    json.dump(value, f)
        s = settings.Settings(folder)
        s.take_over()
        got = s.get()
        return s, (got["read_cores"], got["write_cores"], got["reserve_mb"])

    def test_taken_over_once(self):
        old = {"idle_minutes": 10, "reserve_mb": 700, "threads": 0, "context": 8192}
        new = {"idle_minutes": 10, "reserve_mb": 700, "context": 8192, "read_cores": 0, "write_cores": 0}
        # chosen on the dashboard of 0.2.1
        s, got = self.settings(new, {"options": old, "values": dict(old, threads=3, reserve_mb=900)})
        self.assertEqual(got, (3, 3, 900))
        s.set({"write_cores": 0})
        s.take_over()                                       # not a second time
        self.assertEqual((s.get()["read_cores"], s.get()["write_cores"]), (3, 0))
        # set on the configuration page, which may still hold the old name
        self.assertEqual(self.settings({"threads": 4})[1], (4, 4, 700))
        self.assertEqual(self.settings(new, {"options": old, "values": old})[1], (0, 0, 700))


class ContextOptionTest(unittest.TestCase):
    """The configuration page gives a choice from a list as text."""

    def test_text_and_number(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)

        def options(value):
            with open(os.path.join(folder, "options.json"), "w") as f:
                json.dump({"context": value}, f)
        s = settings.Settings(folder)
        for value, want in (("16384", 16384), (16384, 16384), ("many", 8192), ("", 8192), ("999999", 8192)):
            options(value)
            self.assertEqual(s.get()["context"], want)
        options(8192)                       # as 0.3.0 left it, with a value from the dashboard
        s.set({"context": 32768})
        options("8192")                     # the same setting after the update: the dashboard's stays
        self.assertEqual(s.get()["context"], 32768)
        options("4096")                     # changed there: wins
        self.assertEqual(s.get()["context"], 4096)


class DebugLineTest(unittest.TestCase):
    """The switch and the shape of the lines, without an engine."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.now, self.option, self.out = 1000.0, False, []

    def debug(self):
        return debuglog.Debug(self.dir, lambda: self.option, lambda: {"cores": 4}, lambda: self.now,
                              self.out.append)

    def test_only_the_engines_labels(self):
        with open(os.path.join(os.path.dirname(HERE), "small_moe", "engine", "engine.c"), encoding="utf-8") as f:
            source = f.read()
        for name in debuglog.LABELS:
            self.assertIn('"%s"' % name, source)
        self.assertEqual(debuglog.numbers_only({"phase": "read", "ms": [1, "kitchen"], "what": "write "}),
                         ({"phase": "read", "ms": [1]}, 2))

    def test_switch_and_24_hours(self):
        d = self.debug()
        d.line("x", 1, {"a": 1})
        self.assertEqual((d.on(), self.out), (False, []))
        d.set(True)
        self.assertEqual(self.out, ['debug start {"cores":4}'])
        self.now += 23 * 3600
        self.assertEqual(self.debug().status(), {"on": True, "left_s": 3600})   # kept over a restart
        self.now += 3600
        self.assertFalse(d.on())
        self.assertEqual(self.out[-1], 'debug off {"after_h":24}')
        self.option = True                      # the configuration page
        self.assertTrue(d.on())
        self.now += 24 * 3600
        self.assertFalse(self.debug().on())     # off stays off, although the page still says on
        d = self.debug()
        d.set(True)
        self.assertTrue(d.on())

    def test_only_numbers_and_short_lines(self):
        value = {"a": [1.5, None, True], "text": "secret", "Name": 1, "deep": {"word": ["x", 2]},
                 "long": list(range(100000, 100200)), "nan": float("nan"),
                 "many": {"k%d" % i: i for i in range(100)},
                 "rows": [{"passes": i, "mean_ms": 12.5} for i in range(40)]}
        d = self.debug()
        d.set(True)
        del self.out[:]
        d.line("parts", 77, value)
        self.assertTrue(all(len(x) < debuglog.LINE + 1 and x.startswith('debug ') and '"id":77' in x
                            for x in self.out))
        self.assertNotIn("secret", "".join(self.out))
        self.assertEqual(self.out[-1], 'debug dropped {"id":77,"values":4}')
        got = {}
        for text in self.out[:-1]:
            got.update(json.loads(text.split(" ", 2)[2]))
        whole = [x for k in sorted((k for k in got if k.startswith("long@")), key=lambda k: int(k[5:]))
                 for x in got[k]]
        self.assertEqual(whole, value["long"])
        self.assertEqual((got["many.k99"], got["rows.39"]["passes"], got["a"]), (99, 39, [1.5, None, True]))
        d.line("Bad kind", 1, {"a": 1})
        self.assertNotIn("Bad", "".join(self.out))

    def test_missing_proc_files_do_no_harm(self):
        system = debuglog.System(self.dir)      # an empty folder instead of /
        sampler = debuglog.Sampler(123, system, every=0.01)
        time.sleep(0.05)
        self.assertEqual(list(sampler.stop()), ["s"])

    def test_system_numbers(self):
        sampler = debuglog.Sampler(os.getpid(), debuglog.System(), lambda: 5 * 10 ** 6, every=0.02)
        end = time.thread_time() + 0.3          # processor time, however busy the machine is
        while time.thread_time() < end:
            pass
        got = sampler.stop()
        self.assertEqual(len(got["core_engine_pct"]), os.cpu_count())
        self.assertGreater(sum(got["core_engine_pct"]) / 100 * got["s"], 0.15)     # seconds of work
        self.assertEqual((got["model_mb_before"], got["model_mb_after"]), (5, 5))
        self.assertEqual(debuglog.numbers_only(got)[1], 0)


class DebugAppTest(EngineBase):
    SENTENCE = "Zebrafish quietly juggle porcelain teapots"

    def setUp(self):
        super().setUp()
        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        self.out = []
        self.app.debug.out = self.out.append

    def talk(self):
        with mock.patch("builtins.print") as printed:
            self.assertEqual(self.ask(self.SENTENCE)[0], 200)
            self.wait(lambda: self.app.log and not self.app.engine.busy)
        return self.out + [" ".join(map(str, c.args)) for c in printed.call_args_list]

    def test_off_no_lines_and_no_sampler(self):
        with mock.patch.object(debuglog, "Sampler") as sampler:
            text = self.talk()
        self.assertFalse(sampler.called)
        self.assertFalse([x for x in text if x.startswith("debug")])
        self.assertEqual(self.told()[-1]["try"]["debug"], 0)

    def test_on_lines_without_any_word_of_the_chat(self):
        port = self.server(server.Dashboard)
        self.assertEqual(self.request(port, "/api/debug", {"on": "yes"}, {"X-Small-Moe": "1"})[0], 400)
        self.assertEqual(self.request(port, "/api/debug", {"on": True}, {"X-Small-Moe": "1"})[0], 200)
        text = self.talk()
        self.assertEqual(self.told()[-1]["try"]["debug"], 1)
        kinds = {x.split()[1] for x in text if x.startswith("debug")}
        self.assertTrue(kinds >= {"start", "system", "layers", "pass", "parts", "dropped"}, kinds)
        self.assertTrue(all(len(x) <= 300 for x in text if x.startswith("debug")))
        everything = " ".join(text).lower()
        for word in self.SENTENCE.lower().split() + ["hello", "there", "secret"]:
            self.assertNotIn(word, everything)

    def test_core_test_writes_its_lines_and_restart_is_noted(self):
        self.app.set_debug(True)
        self.app.start_cores()
        self.wait(lambda: not self.app.coretest.running)
        self.assertGreater(len([x for x in self.out if x.startswith("debug pass")]), 18)
        self.assertEqual(len(self.app.log), 0)
        first = self.app.engine.pid()
        os.kill(first, 9)
        self.wait(lambda: self.app.engine.pid() not in (None, first))
        self.assertIn('debug restart {"code":-9}', self.out)


class ModelFileTest(unittest.TestCase):
    def test_magic_and_head_match_model_h(self):
        header = os.path.join(HERE, "..", "small_moe", "engine", "model.h")
        with open(header) as f:
            self.assertIn('"%s"' % model.MAGIC.rstrip(b"\0").decode(), f.read())
        self.assertEqual((model.HEAD.size, model.TENSOR.size), (136, 80))


class CostTest(unittest.TestCase):
    """The arithmetic of the cost, with two examples worked out by hand."""

    def settings(self, **more):
        return dict(settings.DEFAULTS, **more)

    def test_only_electricity(self):
        # 5 W at 0.40 a kWh: 0.005 kW x 0.40 = 0.002 an hour; two hours of work = 0.004
        s = self.settings(power_price=0.40)
        got = cost.money(s, 7200)
        self.assertAlmostEqual(got["power"], 0.004, 15)
        self.assertEqual((got["wear"], got["both"]), (0, got["power"]))
        # 10 words a second written: a million words are 100000 s = 0.002 x 100000 / 3600 = 0.0555...
        self.assertAlmostEqual(cost.money(s, 10 ** 6 / 10)["both"], 1 / 18, 15)

    def test_electricity_and_wear(self):
        # 10 W at 0.36 a kWh = 0.0036 an hour = 0.000001 a second.
        # 157.788 for 5 years of 157788000 s = 0.000001 a second too.
        s = self.settings(power_price=0.36, power_watts=10, device_price=157.788, device_years=5)
        got = cost.money(s, 1000)
        for key, value in (("power", 0.001), ("wear", 0.001), ("both", 0.002)):
            self.assertAlmostEqual(got[key], value, 15)
        # 100 words a second read: a million words are 10000 s = 0.02; one word 0.00000002
        self.assertAlmostEqual(cost.money(s, 10 ** 6 / 100)["both"], 0.02, 15)
        self.assertEqual(cost.plain(cost.word_price(s, 100)), "0.00000002")

    def test_speeds_and_texts(self):
        log = [{"read": 200, "read_s": 2, "written": 10, "write_s": 1},
               {"read": 49, "read_s": 49, "written": 30, "write_s": 3},      # too short to count for reading
               {"read": 100, "read_s": 0, "written": 0, "write_s": 0}]
        self.assertEqual(cost.speeds(log), (100, 10))
        self.assertEqual(cost.speeds(log[1:]), (None, 10))
        self.assertEqual(cost.word_price(self.settings(), 100), 0)          # no price filled in
        self.assertEqual(cost.word_price(self.settings(device_price=80), None), 0)
        self.assertEqual([cost.plain(v) for v in (0, 4.2e-11, 0.0004, 3.0)],
                         ["0", "0.000000000042", "0.0004", "3"])
        self.assertEqual(cost.summary(self.settings(), log, cost.new_total(5)),
                         {"filled": False, "currency": "€", "since": 5, "answers": 0, "hours": 0})

    def test_settings_values(self):
        good = {"power_price": 0.25, "power_watts": 0, "device_price": 5000, "device_years": 0.5, "currency": "Fr."}
        self.assertEqual(settings.clean_settings(dict(good, currency="CHF")), dict(good, currency="CHF"))
        for key in cost.LIMITS:
            for bad in (float("nan"), float("inf"), True, False, "1", None, -1, 10 ** 30):
                self.assertEqual(settings.clean_settings({key: bad}), {}, (key, bad))
        for text in ("€", "EUR", "$", "kr", "﷼"):
            self.assertTrue(cost.good_currency(text), text)
        for text in ("", "EURO", "<b>", "1", " €", 5, None):
            self.assertFalse(cost.good_currency(text), text)

    def test_old_request_file_and_totals(self):
        old = [{"t": 100, "read": 60, "written": 5, "read_s": 1.5, "write_s": 0.5},
               {"t": 200, "read": 10, "written": 7, "read_s": 0.5, "write_s": 1}]
        entries, total = cost.load(old, 999)
        self.assertEqual(entries, old)
        self.assertEqual(total, {"read_s": 2, "write_s": 1.5, "words": 82, "answers": 2, "since": 100})
        kept = {"read_s": 9, "write_s": 8, "words": 7, "answers": 6, "since": 5}
        self.assertEqual(cost.load({"log": old[1:], "total": kept}, 999), (old[1:], kept))
        for broken in (None, "x", {}, {"log": 3, "total": {"read_s": float("nan")}}, []):
            self.assertEqual(cost.load(broken, 999), ([], cost.new_total(999)))

    def test_settings_of_an_older_version_stay(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        with open(os.path.join(folder, "settings.json"), "w") as f:
            json.dump({"options": {"reserve_mb": 700}, "values": {"reserve_mb": 900}}, f)
        with open(os.path.join(folder, "options.json"), "w") as f:     # the new options, at their defaults
            json.dump(settings.DEFAULTS, f)
        self.assertEqual(settings.Settings(folder).get()["reserve_mb"], 900)
        with open(os.path.join(folder, "options.json"), "w") as f:
            json.dump(dict(settings.DEFAULTS, power_price=0.3), f)        # another setting: it stays
        got = settings.Settings(folder).get()
        self.assertEqual((got["reserve_mb"], got["power_price"]), (900, 0.3))
        with open(os.path.join(folder, "options.json"), "w") as f:
            json.dump(dict(settings.DEFAULTS, reserve_mb=800), f)          # this one: the page wins
        self.assertEqual(settings.Settings(folder).get()["reserve_mb"], 800)


class CostAppTest(EngineBase):
    PAGE = {"X-Small-Moe": "1"}

    def saved(self):
        with open(os.path.join(self.dir, "requests.json")) as f:
            return json.load(f)

    def answered(self, count, **more):
        status, data = self.ask("hi", **more)
        self.assertEqual(status, 200, data)
        self.wait(lambda: self.app.total["answers"] == count and not self.app.engine.busy)
        return data

    def test_no_price(self):
        self.assertNotIn("cost", json.loads(self.answered(1))["usage"])
        about = json.loads(self.request(self.server(server.Api), "/v1/models", None)[1])["data"][0]
        self.assertNotIn("pricing", about)
        self.app.settings.set({"power_price": 0.36, "power_watts": 10})     # 1e-6 a second
        self.app.log.clear()
        about = json.loads(self.request(self.server(server.Api), "/v1/models", None)[1])["data"][0]
        self.assertNotIn("pricing", about)              # no speed of this model measured yet
        self.app.log.append({"model": D, "read": 140, "read_s": 1, "written": 10, "write_s": 1})
        about = json.loads(self.request(self.server(server.Api), "/v1/models", None)[1])["data"][0]
        self.assertEqual(about["pricing"], {"prompt": "0.00000000714286", "completion": "0.0000001",
                                            "input_cache_read": "0"})
        self.app.settings.set({"power_price": 0})
        self.assertFalse(self.app.state()["cost"]["filled"])

    def test_prices_usage_log_and_reset(self):
        port = self.server(server.Dashboard)
        for bad in ({"power_price": "0,3"}, {"power_price": True}, {"power_price": float("nan")},
                    {"device_years": 0}, {"currency": "EURO"}):
            status, data = self.request(port, "/api/settings", bad, self.PAGE)
            self.assertEqual(status, 400, bad)
            self.assertIn("The currency is" if "currency" in bad else "shown limits", data)
            self.assertEqual("currency" in data, "currency" in bad)
        new = {"power_price": 0.36, "power_watts": 10, "device_price": 157.788, "currency": "kr"}
        self.assertEqual(self.request(port, "/api/settings", new, self.PAGE)[0], 200)
        with mock.patch("builtins.print") as printed:
            usage = json.loads(self.answered(1))["usage"]
        self.assertLessEqual(usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"])
        line = [c.args[0] for c in printed.call_args_list if str(c.args[0]).startswith("answer ")][0]
        entry = self.app.log[-1]
        seconds = entry["read_s"] + entry["write_s"]
        self.assertGreater(seconds, 0)
        for value in (usage["cost"], json.loads(line[7:])["cost"]):
            self.assertAlmostEqual(value, seconds * 2e-6, 12)
        chunks = self.answered(2, stream=True, stream_options={"include_usage": True})
        # reading is only measured on answers with enough new words
        self.app.log.appendleft({"model": D, "read": 100, "read_s": 1, "written": 0, "write_s": 0})
        self.assertIn('"cost": ', chunks)
        price = json.loads(self.request(self.server(server.Api), "/v1/models", None)[1])["data"][0]["pricing"]
        self.assertEqual(price["input_cache_read"], "0")
        self.assertRegex(price["completion"], r"^0(\.\d+)?$")
        money = json.loads(self.request(port, "/api/state", None)[1])["cost"]
        self.assertEqual((money["currency"], money["answers"]), ("kr", 2))
        self.assertAlmostEqual(money["total"]["both"], 2 * seconds * 2e-6, 12)
        saved = self.saved()
        self.assertEqual(saved["total"]["answers"], 2)
        self.assertEqual(state.App(self.dir, sme=FAKE, files={D: self.files}).total, saved["total"])  # after a restart
        self.assertEqual(self.request(port, "/api/cost/reset", {}, {})[0], 403)
        self.assertEqual(self.request(port, "/api/cost/reset", {}, self.PAGE)[0], 200)
        self.assertEqual((self.app.total["answers"], self.app.total["write_s"], len(self.app.log)), (0, 0, 3))
        self.assertEqual(self.saved()["total"]["answers"], 0)

    def test_core_test_is_not_counted(self):
        job = mock.Mock(source="test")
        self.app._log(job, {"n": 5, "write_s": 3})
        self.assertEqual((self.app.total["answers"], len(self.app.log)), (0, 0))


class ModelsTest(EngineBase):
    """The default model is on the card, the Mobile one and E4B are on a server."""
    PAGE = {"X-Small-Moe": "1"}

    def more(self):
        Fake.sha, Fake.cut, Fake.ranges = None, 0, []
        self.web = serve(ThreadingHTTPServer(("127.0.0.1", 0), Fake))
        usage = namedtuple("u", "total used free")
        patch = mock.patch.object(shutil, "disk_usage", return_value=usage(0, 0, 100 * GB))
        self.disk = patch.start()
        self.addCleanup(patch.stop)
        return {"host": "http://127.0.0.1:%d" % self.web.server_port}

    def more_files(self):
        return {MOBILE: (("e/f", STORED, len(PHONE), "model.safetensors"), self.files[1]),
                E4B: (("g/h", BIG_STORED, len(BIG)), ("i/j", BIG_HELPER, len(BIG_HELP)))}

    def setUp(self):
        super().setUp()
        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        self.port = self.server(server.Dashboard)

    def tearDown(self):
        super().tearDown()
        self.web.shutdown()
        self.web.server_close()

    def post(self, path, body):
        status, data = self.request(self.port, path, body, self.PAGE)
        return status, json.loads(data)

    def tick_until(self, ready):
        def look():
            self.app.tick()
            return ready()
        self.wait(look)

    def models(self):
        m = json.loads(self.request(self.port, "/api/state", None)[1])["models"]
        return dict(m["all"], **{k: m[k] for k in ("start", "in_use", "by", "why", "at", "problem")})

    def runs(self, name):
        args = self.app.engine.args
        return bool(args) and args[2].endswith(name) and self.app.engine.pid() and os.path.exists(args[2] + ".log")

    def get(self, name):
        """Download a model and wait until it is prepared."""
        self.assertEqual(self.post("/api/model/download", {"model": name})[0], 200)
        self.tick_until(lambda: self.app.ready(name))

    def running(self, name):
        sme = catalog.MODELS[name]["prepared"]
        self.tick_until(lambda: self.runs(sme) and self.app.engine.status()["state"] == "ready")

    def use(self, name):
        if not self.app.ready(name):
            self.get(name)
        self.assertEqual(self.post("/api/model/use", {"model": name})[0], 200)
        self.running(name)

    def use_mobile(self):
        self.use(MOBILE)

    def api(self, path="/v1/models"):
        status, data = self.request(self.server(server.Api), path, None)
        return status, json.loads(data)

    def chat_to(self, name, **more):
        """An API request that names a model: (status, answer)."""
        status, data = self.ask("hi", model=name, **more)
        return status, data if more.get("stream") else json.loads(data)

    def idle(self):
        self.wait(lambda: not self.app.engine.busy and not self.app.engine.waiting)

    def told_to(self, name):
        with open(self.app.converters[name].out + ".log", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_start_model_in_use_after_a_start(self):
        m = self.models()
        self.assertEqual((m["start"], m["in_use"], m["by"], m[D]["ready"]), (D, D, "start", True))
        self.assertAlmostEqual(m["at"], time.time(), delta=600)
        self.assertEqual((m[MOBILE]["missing"], m[MOBILE]["on_card"], m[MOBILE]["downloaded"]),
                         (len(PHONE), 0, False))
        self.assertEqual(Fake.ranges, [])
        # the choice alone, as from the configuration page, downloads and changes nothing
        with open(os.path.join(self.dir, "options.json"), "w") as f:
            json.dump({"model": MOBILE}, f)
        for _ in range(3):
            self.app.tick()
        self.assertEqual((self.models()["start"], self.models()["in_use"], Fake.ranges), (MOBILE, D, []))
        self.assertTrue(self.app.command()[2].endswith("gemma.sme"))

    def test_download_does_not_switch(self):
        self.get(MOBILE)
        for _ in range(3):
            self.app.tick()
        m = self.models()
        self.assertEqual((m["in_use"], m["start"], m[MOBILE]["ready"]), (D, D, True))
        self.assertEqual(Fake.ranges, [None])           # the phone file only: the helper is there

    def test_one_download_at_a_time(self):
        with mock.patch.object(self.app.downloaders[MOBILE], "busy", return_value=True):
            status, data = self.post("/api/model/download", {"model": E4B})
        self.assertEqual(status, 400)
        self.assertIn("Another download", data["error"])
        self.assertEqual(Fake.ranges, [])

    def test_list_of_ready_models(self):
        self.assertEqual([x["id"] for x in self.api()[1]["data"]], [D])
        self.get(E4B)
        self.get(MOBILE)
        listed = self.api()[1]["data"]
        self.assertEqual([(x["id"], x["name"], x["status"]["value"]) for x in listed],
                         [(n, catalog.MODELS[n]["name"], "loaded" if n == D else "unloaded")
                          for n in (D, MOBILE, E4B)])          # the order of the catalogue
        with mock.patch.dict(catalog.MODELS[E4B], context=4096):
            self.assertEqual([x["context_length"] for x in self.api()[1]["data"]], [8192, 8192, 4096])
        self.assertEqual(self.api("/v1/models/" + E4B)[1], self.api()[1]["data"][2])
        self.assertEqual(self.api("/v1/models/ling-3-tiny")[0], 404)
        self.assertEqual(self.api("/v1/models/other")[0], 404)

    def test_price_only_for_measured_models(self):
        self.get(MOBILE)
        self.app.settings.set({"power_price": 0.36})
        self.app.log.clear()
        self.app.log.append({"model": MOBILE, "read": 100, "read_s": 1, "written": 20, "write_s": 1})
        self.assertEqual([("pricing" in x) for x in self.api()[1]["data"]], [False, True])

    def test_a_request_switches_both_ways(self):
        self.get(MOBILE)
        self.app.coretest.result = {"made": "for the first model"}
        status, answer = self.chat_to(MOBILE)
        self.assertEqual((status, answer["model"]), (200, MOBILE))
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["start"]), (MOBILE, "program", D))
        self.assertIsNone(self.app.coretest.result)
        self.assertEqual(len([x for x in self.told_to(MOBILE) if "text" in x]), 1)
        self.idle()
        status, data = self.chat_to(D, stream=True)
        self.assertEqual(status, 200)
        chunks = [json.loads(x[6:]) for x in data.split("\n\n") if x.startswith("data: {")]
        self.assertEqual({c["model"] for c in chunks}, {D})
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), "Hello there سلام")
        self.assertEqual((self.models()["in_use"], self.models()["start"]), (D, D))
        self.idle()
        self.assertEqual([e["model"] for e in self.app.log], [MOBILE, D])

    def test_missing_name_is_the_model_in_use(self):
        self.get(MOBILE)
        self.assertEqual(self.chat_to(MOBILE)[0], 200)
        for more in ({}, {"model": ""}, {"model": None}):
            status, data = self.ask("hi", **more)
            self.assertEqual((status, json.loads(data)["model"]), (200, MOBILE), more)

    def test_unknown_and_not_ready_names(self):
        for name, what in (("gpt", "does not exist"), (E4B, "is not on the card"), (7, "does not exist"),
                           (["x"], "does not exist")):
            status, answer = self.chat_to(name)
            self.assertEqual((status, answer["error"]["code"]), (404, "model_not_found"), name)
            self.assertIn(what, answer["error"]["message"])
            self.assertIn("Ready: %s." % D, answer["error"]["message"])
        with mock.patch.dict(os.environ, FAKE_CONVERT_FAIL="1"):
            self.post("/api/model/download", {"model": MOBILE})
            self.tick_until(lambda: self.app.converters[MOBILE].error)
        self.assertIn("is not ready yet", self.chat_to(MOBILE)[1]["error"]["message"])
        self.assertEqual((self.app.engine.number, self.app.engine.waiting), (0, 0))   # nothing was queued

    def test_two_waiting_requests_for_two_models(self):
        self.get(MOBILE)
        self.get(E4B)
        jobs = [self.app.ask({"messages": [{"role": "user", "content": "SLOW"}], "model": n}, "api").job
                for n in (MOBILE, E4B)]
        for job, name in zip(jobs, (MOBILE, E4B)):
            events = list(self.app.engine.follow(job))
            self.assertEqual((events[-1][0], job.model), ("done", name), events)
            self.assertTrue([x for x in self.told_to(name) if "text" in x])
        self.assertEqual((self.models()["in_use"], self.models()["by"]), (E4B, "program"))

    def test_a_request_without_a_name_does_not_undo_use(self):
        self.get(MOBILE)
        first = self.app.ask({"messages": [{"role": "user", "content": "SLOW"}]}, "api").job
        self.wait(lambda: self.app.engine.busy)
        second = self.app.ask({"messages": [{"role": "user", "content": "hi"}]}, "api").job
        self.app.use_model(MOBILE)              # while the second one waits
        for job in (first, second):
            self.assertEqual(list(self.app.engine.follow(job))[-1][0], "done")
        self.idle()
        self.assertEqual(len([x for x in self.told_to(D) if "text" in x]), 2)
        self.running(MOBILE)
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["start"]), (MOBILE, "page", MOBILE))

    def test_use_makes_it_the_start_model(self):
        self.use(MOBILE)
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["start"]), (MOBILE, "page", MOBILE))
        self.assertEqual(self.post("/api/model/use", {"model": E4B})[0], 400)      # not ready

    def restarted(self):
        self.app.engine.close()
        return state.App(self.dir, sme=FAKE, files=dict({D: self.files}, **self.more_files()))

    def test_after_an_app_restart(self):
        self.get(MOBILE)
        self.assertEqual(self.chat_to(MOBILE)[0], 200)
        app = self.restarted()                  # the start model, not what a program asked for
        self.assertEqual((app.in_use(), app._by), (D, "start"))
        self.assertEqual(app.settings.get()["model"], D)

    def test_after_an_app_restart_without_the_start_model(self):
        self.get(MOBILE)
        self.assertEqual(self.chat_to(MOBILE)[0], 200)
        self.idle()
        asked = self.app._at
        self.app.remove_model(D)
        app = self.restarted()                  # the last one used, and who asked for it
        self.assertEqual((app.in_use(), app._by, app._at), (MOBILE, "program", asked))

    def test_delete_of_the_model_in_use(self):
        self.get(MOBILE)
        self.get(E4B)
        self.use(E4B)
        self.use(MOBILE)
        self.assertEqual(self.chat_to(E4B)[0], 200)
        self.idle()
        self.assertEqual(self.models()[E4B]["next"], MOBILE)       # the start model
        self.assertEqual(self.post("/api/model/remove", {"model": E4B})[0], 200)
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["why"], m[E4B]["on_card"]), (MOBILE, "fallback", "deleted", 0))
        self.running(MOBILE)
        self.assertEqual(self.post("/api/model/remove", {"model": MOBILE})[0], 200)
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["why"], m["start"]), (D, "fallback", "deleted", MOBILE))

    def test_delete_of_the_only_ready_model_then_the_first_new_one(self):
        self.assertEqual(self.post("/api/model/remove", {"model": D})[0], 200)
        self.assertIsNone(self.app.engine.pid())
        m = self.models()
        self.assertEqual((m["in_use"], m[D]["next"], self.api()[1]["data"]), (None, None, []))
        self.assertEqual(self.ask("hi")[0], 503)
        self.get(E4B)                           # the first ready one is in use
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["why"], m["start"]), (E4B, "fallback", "only", D))
        self.running(E4B)

    def test_delete_while_it_answers(self):
        self.get(MOBILE)
        job = self.app.ask({"messages": [{"role": "user", "content": "LONG"}]}, "api").job
        waiting = self.app.ask({"messages": [{"role": "user", "content": "hi"}], "model": D}, "api").job
        events = self.app.engine.follow(job)
        next(events)
        self.app.remove_model(D)
        self.assertEqual(list(events)[-1], ("error", "The model was deleted."))
        self.assertEqual(list(self.app.engine.follow(waiting)),
                         [("error", "The model was changed. Ask again.")])
        self.running(MOBILE)

    def test_saved_beginning_of_each_model(self):
        self.app.engine.settle = 0.1
        self.get(MOBILE)
        tools_ = [list_tool()]
        kept = self.app.keepers[D], self.app.keepers[MOBILE]

        def saved(k):
            self.wait(lambda: k.note is not None and k.valid())
        self.assertEqual(self.ask("hi", model=D, tools=tools_)[0], 200)
        saved(kept[0])
        self.assertEqual(self.ask("hi", model=MOBILE, tools=tools_)[0], 200)
        saved(kept[1])
        self.assertEqual(sorted(f for f in os.listdir(self.dir) if f.startswith("toollist")),
                         sorted("toollist.%s.%s" % (n, e) for n in (D, MOBILE) for e in ("json", "state")))
        n = len(self.told_to(D))
        self.assertEqual(self.ask("hi", model=D, tools=tools_)[0], 200)        # back: loaded, not read
        time.sleep(0.5)
        since = [x.get("cmd") or x.get("max") for x in self.told_to(D)[n:] if "cmd" in x or "text" in x]
        self.assertIn("load", since)
        self.assertNotIn("save", since)
        self.assertNotIn(1, since)
        self.app.remove_model(MOBILE)
        self.assertEqual(sorted(f for f in os.listdir(self.dir) if f.startswith("toollist")),
                         ["toollist.%s.%s" % (D, e) for e in ("json", "state")])

    def test_old_saved_beginning_is_renamed(self):
        self.app.engine.settle = 0.1
        self.assertEqual(self.ask("hi", tools=[list_tool()])[0], 200)
        self.wait(lambda: self.app.keeper.note is not None and self.app.keeper.valid())
        self.app.engine.close()
        for new, old in zip(keeper.names(D), keeper.names("")):
            os.replace(os.path.join(self.dir, new), os.path.join(self.dir, old))
        app = self.restarted()
        self.assertTrue(app.keepers[D].valid())
        self.assertEqual(sorted(f for f in os.listdir(self.dir) if f.startswith("toollist")),
                         sorted(keeper.names(D)))
        with open(os.path.join(self.dir, "toollist.json"), "w") as f:   # of no model: it goes
            f.write("{}")
        keeper.take_over(self.dir, catalog.MODELS)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "toollist.json")))

    def test_speeds_and_prices_of_the_model_in_use(self):
        self.use_mobile()
        self.app.settings.set({"power_price": 0.36})
        entry = {"t": 1, "read": 100, "read_s": 1, "written": 10, "write_s": 1}
        self.app.log.clear()
        self.app.log.extend([dict(entry), dict(entry, model=MOBILE, written=20)])
        watts = 5 / 1000 / 3600 * 0.36
        self.assertEqual(self.app.word_prices(MOBILE)[1], cost.plain(watts / 20))
        got = json.loads(self.request(self.port, "/api/state", None)[1])["cost"]
        self.assertAlmostEqual(got["write"]["both"], 10 ** 6 / 20 * watts, 12)
        self.assertEqual(self.app.word_prices(D)[1], cost.plain(watts / 10))

    def test_failed_conversion_and_prepare_again(self):
        with mock.patch.dict(os.environ, FAKE_CONVERT_FAIL="1"):
            self.post("/api/model/download", {"model": MOBILE})
            self.tick_until(lambda: self.app.converters[MOBILE].error)
        m = self.models()
        self.assertIn("no luck", m[MOBILE]["problem"])
        self.assertEqual((m["in_use"], m[MOBILE]["prepare_failed"]), (D, True))
        self.assertEqual(self.ask("hi")[0], 200)
        self.assertEqual(self.post("/api/model/prepare", {"model": MOBILE})[0], 200)
        self.tick_until(lambda: self.app.ready(MOBILE))
        self.assertEqual(self.models()["in_use"], D)

    def test_failed_download(self):
        Fake.sha = "0" * 64
        self.post("/api/model/download", {"model": MOBILE})
        self.tick_until(lambda: self.app.downloaders[MOBILE].state == "error")
        m = self.models()
        self.assertIn("damaged", m[MOBILE]["problem"])
        self.assertEqual(m["in_use"], D)

    def test_not_enough_space(self):
        self.disk.return_value = namedtuple("u", "total used free")(0, 0, 500 * 10 ** 6)
        status, data = self.post("/api/model/download", {"model": MOBILE})
        self.assertEqual(status, 400)
        self.assertIn("1.3 GB is missing", data["error"])
        self.assertGreater(self.models()[MOBILE]["short"], 10 ** 9)
        self.assertEqual(Fake.ranges, [])
        for bad in ({}, {"model": "x"}, {"model": 1}, {"model": []}):
            for action in ("download", "stop", "use", "remove", "prepare"):
                self.assertEqual(self.post("/api/model/" + action, bad)[0], 400, (action, bad))

    def test_remove_from_the_card(self):
        self.get(MOBILE)
        freed = self.models()[D]["on_card"]
        self.assertEqual(freed, sum(os.path.getsize(os.path.join(self.dir, "model", n))
                                    for n in (GGUF, "gemma.sme")))
        self.assertEqual(self.post("/api/model/remove", {"model": D})[0], 200)
        left = os.listdir(os.path.join(self.dir, "model"))
        self.assertIn(HELPER, left)
        self.assertNotIn(GGUF, left)
        self.assertNotIn("gemma.sme", left)
        m = self.models()
        self.assertEqual((m["in_use"], m[MOBILE]["ready"], m[D]["on_card"]), (MOBILE, True, 0))
        self.assertEqual(m[D]["missing"], self.files[0][2])
        # word lists are built from the helper now
        self.assertEqual(self.app.gguf(), os.path.join(self.dir, "model", HELPER))
        with open(os.path.join(self.dir, "model", "model.json")) as f:
            self.assertIn(STORED, json.load(f))

    def test_start_model_stays_when_another_option_changes(self):
        options = os.path.join(self.dir, "options.json")

        def configure(**values):
            with open(options, "w") as f:
                json.dump(values, f)

        configure(model=D, reserve_mb=700)
        self.app.settings.set({"model": MOBILE})
        configure(model=D, reserve_mb=800)
        self.assertEqual(self.app.start_model(), MOBILE)
        self.app.settings.set({"reserve_mb": 900})
        self.assertEqual(self.app.start_model(), MOBILE)
        configure(model=MOBILE, reserve_mb=800)
        self.assertEqual(self.app.start_model(), MOBILE)
        self.app.settings.set({"model": D})
        self.assertEqual(self.app.start_model(), D)
        configure(model=D, reserve_mb=800)          # the configuration page changed it
        self.assertEqual(self.app.start_model(), D)

    def test_back_after_three_failed_starts(self):
        crash = MOBILE + ".sme"
        self.get(MOBILE)
        with mock.patch.dict(os.environ, FAKE_CRASH=crash), mock.patch("builtins.print"):
            self.assertEqual(self.post("/api/model/use", {"model": MOBILE})[0], 200)
            self.tick_until(lambda: self.app.start_model() == D and self.app.model_problem)
            self.tick_until(lambda: self.runs("gemma.sme") and self.app.engine.status()["state"] == "ready")
        m = self.models()
        self.assertEqual((m["start"], m["in_use"], m["by"], m["why"]), (D, D, "fallback", "failed"))
        for part in ("Gemma 4 E2B Mobile", "3 times", "Gemma 4 E2B (4-bit)", "code 4"):
            self.assertIn(part, m["problem"])
        self.assertEqual(self.ask("hi")[0], 200)
        # choosing again clears the message and tries again
        self.use_mobile()
        self.assertEqual((self.models()["problem"], self.models()["in_use"]), ("", MOBILE))
        self.assertEqual(self.ask("hi")[0], 200)
        self.wait(lambda: not self.app._trial)          # it answered: the change is good

    def test_back_after_a_program_asked_for_a_broken_model(self):
        self.get(MOBILE)
        with mock.patch.dict(os.environ, FAKE_CRASH=MOBILE + ".sme"), mock.patch("builtins.print"):
            self.assertEqual(self.chat_to(MOBILE)[0], 500)
            self.tick_until(lambda: self.app.model_problem)
        m = self.models()
        self.assertEqual((m["start"], m["in_use"], m["why"]), (D, D, "failed"))

    def test_later_crashes_do_not_change_the_model(self):
        self.use_mobile()
        self.assertEqual(self.ask("hi")[0], 200)
        self.wait(lambda: self.app.log and not self.app.engine.busy)
        self.app.engine.fails = 5
        self.app.tick()
        self.assertEqual((self.app.in_use(), self.app.model_problem), (MOBILE, ""))

    def test_start_model_returns_after_it_is_prepared_again(self):
        self.get(MOBILE)
        self.app.engine.close()
        with open(self.app.converters[D].out, "r+b") as f:
            f.write(b"SMEG4v1\0")                   # as an older version prepared it
        self.app = self.restarted()
        self.app.tick()
        self.assertEqual(self.app.in_use(), MOBILE)
        self.wait(lambda: self.app.ready(D) and not self.app.converters[D].running)
        self.assertEqual((self.app.in_use(), self.app._by), (D, "start"))

    def test_back_also_when_the_card_is_full(self):
        self.get(MOBILE)
        with mock.patch.dict(os.environ, FAKE_CRASH=MOBILE + ".sme"), mock.patch("builtins.print"):
            self.assertEqual(self.post("/api/model/use", {"model": MOBILE})[0], 200)
            with mock.patch.object(self.app.settings, "set", side_effect=OSError(28, "No space left")):
                def look():
                    try:
                        self.app.tick()
                    except OSError:
                        pass
                    return self.app.model_problem
                self.wait(look)
                self.assertEqual(self.app.in_use(), D)

    def test_a_refused_delete_keeps_the_model_in_use(self):
        self.get(MOBILE)
        with mock.patch.object(state, "GONE", 0.1), mock.patch.object(self.app.engine, "drop", return_value=True):
            self.assertEqual(self.post("/api/model/remove", {"model": D})[0], 400)
        m = self.models()
        self.assertEqual((m["in_use"], m["by"], m["why"], m[D]["ready"]), (D, "start", "", True))

    def test_message_goes_when_the_model_answers_after_all(self):
        self.app.model_problem = "“%s” did not start 3 times in a row." % catalog.MODELS[D]["name"]
        self.assertEqual(self.ask("hi")[0], 200)
        self.wait(lambda: not self.app.model_problem)
        self.assertEqual(self.restarted().model_problem, "")


    def test_one_more_entry_in_the_table(self):
        third = dict(catalog.MODELS[MOBILE], name="Third", stored="third.safetensors", prepared="third.sme")
        with mock.patch.dict(catalog.MODELS, {"third": third}):
            app = state.App(self.dir, sme=FAKE, files={D: self.files, "third": (
                ("e/f", "third.safetensors", len(PHONE), "model.safetensors"), self.files[1])})
            self.assertEqual(list(app.models_status()["all"]), list(catalog.MODELS))
            self.assertEqual(list(catalog.MODELS)[-1], "third")
            with open(os.path.join(app.folder, "third.safetensors"), "wb") as f:
                f.write(PHONE)
            self.assertEqual(app.models_status()["all"]["third"]["on_card"], len(PHONE))
            app.remove_model("third")
            self.assertFalse(os.path.exists(os.path.join(app.folder, "third.safetensors")))
            self.assertTrue(os.path.exists(os.path.join(app.folder, HELPER)))

    def on_card(self):
        return set(os.listdir(self.app.folder))

    def converted_from(self, name):
        with open(self.app.converters[name].out, "rb") as f:
            return json.loads(f.read(1024)[512:].rstrip(b"\0"))

    def test_each_model_has_its_helper(self):
        app = state.App(self.dir, sme=FAKE)         # the lists of the table itself
        listed = {n: [(f["repo"], f["remote"], f["size"]) for f in d.files] for n, d in app.downloaders.items()}
        self.assertEqual(listed[E4B], [
            ("google/gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-E4B_q4_0-it.gguf", 5154941280),
            ("ggml-org/gemma-4-E4B-it-GGUF", "mtp-gemma-4-E4B-it-Q4_0.gguf", 59678240)])
        self.assertEqual(listed[D][1], listed[MOBILE][1])
        self.assertEqual(listed[D][1], ("ggml-org/gemma-4-E2B-it-GGUF", "mtp-gemma-4-E2B-it-Q4_0.gguf", 59235872))
        self.assertEqual(app.downloaders[E4B].spare, 4 * 10 ** 9)
        self.assertEqual(app.converters[E4B].out, os.path.join(app.folder, "gemma-4-e4b.sme"))

    def test_update_of_a_card_with_e2b_downloads_nothing(self):
        before = self.on_card()
        for _ in range(3):
            self.app.tick()
        m = self.models()
        self.assertEqual((m["in_use"], m[D]["ready"], m[D]["missing"]), (D, True, 0))
        self.assertEqual((m[E4B]["missing"], m[E4B]["on_card"], m[E4B]["downloaded"]),
                         (len(BIG) + len(BIG_HELP), 0, False))
        self.assertEqual(Fake.ranges, [])
        self.assertLessEqual(before, self.on_card())        # no file lost

    def test_e4b_its_helper_and_42_layers(self):
        self.use(E4B)
        self.assertEqual(Fake.ranges, [None, None])         # the model and its own helper
        self.assertEqual(self.converted_from(E4B), [BIG_STORED, BIG_HELPER])
        self.assertEqual(self.converted_from(D), [GGUF, HELPER])
        self.assertEqual((len(self.app.layers()), len(self.app.resident()[1])), (42, 42))
        self.assertEqual(self.ask("hi")[0], 200)
        # E2B goes: nothing else needs its helper, so that goes too
        mine = sum(os.path.getsize(os.path.join(self.app.folder, n)) for n in (GGUF, "gemma.sme", HELPER))
        self.assertEqual(self.models()[D]["on_card"], mine)
        self.assertEqual(self.post("/api/model/remove", {"model": D})[0], 200)
        self.assertFalse({GGUF, "gemma.sme", HELPER} & self.on_card())
        self.assertLessEqual({BIG_STORED, BIG_HELPER, "gemma-4-e4b.sme"}, self.on_card())
        self.assertEqual(self.models()[D]["missing"], self.files[0][2] + self.files[1][2])
        self.assertEqual(self.models()[MOBILE]["on_card"], 0)
        self.assertEqual(self.app.vocabulary(), len(BIG_HELP))

    def test_removing_e4b_removes_only_its_helper(self):
        self.use(E4B)
        self.use(D)
        self.assertEqual(self.post("/api/model/remove", {"model": E4B})[0], 200)
        self.assertFalse({BIG_STORED, BIG_HELPER, "gemma-4-e4b.sme"} & self.on_card())
        self.assertLessEqual({GGUF, "gemma.sme", HELPER}, self.on_card())
        self.assertEqual(self.models()[E4B]["missing"], len(BIG) + len(BIG_HELP))
        self.assertNotIn(BIG_HELPER, self.app.downloaders[E4B]._saved_meta())

    def test_shared_helper_stays_while_one_e2b_needs_it(self):
        self.use_mobile()
        self.use(E4B)
        self.assertEqual(self.post("/api/model/remove", {"model": D})[0], 200)
        self.assertIn(HELPER, self.on_card())
        self.assertEqual(self.post("/api/model/remove", {"model": MOBILE})[0], 200)
        self.assertNotIn(HELPER, self.on_card())
        self.assertIn(BIG_HELPER, self.on_card())

    def test_contexts_of_e4b(self):
        offered = dict(catalog.contexts(E4B))
        self.assertEqual(list(offered), list(catalog.CONTEXTS))
        self.assertEqual((offered[8192], offered[131072]), (160 * MB + (8192 + 2560) * 13380, 160 * MB + (131072 + 2560) * 13380))

    def test_warning_when_the_pi_is_too_small(self):
        def warnings(space, own=0):
            with mock.patch.object(state, "meminfo", return_value=(8 * GB, space)), \
                    mock.patch.object(state, "rss_anon", return_value=own):
                return {n: m["warnings"] for n, m in self.app.models_status()["all"].items()}

        small = warnings(4 * GB)    # E4B: 3.1 + 0.16 + (words + 2560) * 13380 bytes + 0.7 GB
        self.assertEqual(sorted(small[E4B]), list(catalog.CONTEXTS))
        self.assertIn("This may be too much for this Pi", small[E4B][16384])
        self.assertIn("4.2 GB", small[E4B][16384])
        self.assertEqual((small[D], small[MOBILE]), ({}, {}))
        self.assertEqual(warnings(8 * GB)[E4B], {})
        with mock.patch.object(self.app.engine, "pid", return_value=1):     # its own memory comes back
            self.assertEqual(sorted(warnings(4 * GB, GB)[E4B]), [131072])
        self.assertEqual(warnings(0)[E4B], {})              # size of the memory unknown
        self.app.settings.set({"context": 12000, "reserve_mb": 3000})
        self.assertIn(12000, warnings(6 * GB)[E4B])         # a length that is not in the list
        # said, not forbidden
        self.assertEqual(self.post("/api/model/download", {"model": E4B})[0], 200)

    def test_table_config_and_docs_agree(self):
        root = os.path.join(HERE, "..")
        with open(os.path.join(root, "small_moe", "config.yaml")) as f:
            config = f.read()
        self.assertIn("model: list(%s)" % "|".join(catalog.MODELS), config)
        self.assertIn("  model: %s\n" % catalog.DEFAULT, config)
        for doc in ("README.md", os.path.join("small_moe", "DOCS.md")):
            with open(os.path.join(root, doc), encoding="utf-8") as f:
                text = f.read()
            for m in catalog.MODELS.values():
                self.assertIn(m["link"], text)
                self.assertIn(m["name"].split(" (")[0], text)

    def test_word_table_is_read_once(self):
        words = self.app.wordlists
        gguf_vocab(os.path.join(self.app.folder, HELPER), VOCAB, TYPES)
        with mock.patch.object(state.download.Downloader, "complete", return_value=True), \
                mock.patch.object(wordlist, "read_vocab", wraps=wordlist.read_vocab) as read:
            self.wait(lambda: words.status()["scripts"])
            found = words.status()
            self.assertEqual((found["total"], found["scripts"][0]["id"]), (len(VOCAB), "latin"))
            again = wordlists.Wordlists(words.folder, words.gguf, vocabulary=words.vocabulary)
            self.assertEqual(again.status()["scripts"], found["scripts"])
            self.assertEqual(read.call_count, 1)


LING = "ling-3-tiny"
LING_GGUF = catalog.MODELS[LING]["stored"]
EXPERT = catalog.MODELS[LING]["experts"]["bytes"]


class LingUnitTest(unittest.TestCase):
    def test_catalog(self):
        m = catalog.MODELS[LING]
        self.assertEqual(catalog.files(LING), (("bartowski/Ling-3.0-tiny-GGUF", LING_GGUF, 4623917248, LING_GGUF),))
        self.assertEqual((m["prepared"], m["context"], m["chat_ram"], m["layers"], m["back"], m["licence"]),
                         ("ling-3-tiny.sme", 131072, (142 * MB, 3600), 24, 0, "MIT"))
        self.assertEqual(m["experts"], {"bytes": 1327104, "count": 2944, "least": 64})
        self.assertEqual(m["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        for other in (D, MOBILE, E4B):
            entry = catalog.MODELS[other]
            self.assertEqual((entry["talk"], entry["experts"], entry["back"]), ("chat", None, 2048))
            self.assertEqual(entry["sampling"], {"temperature": 1.0, "top_p": 0.95, "top_k": 64})

    def test_magic_and_head_match_moe_h(self):
        with open(os.path.join(HERE, "..", "small_moe", "engine", "moe.h")) as f:
            header = f.read()
        self.assertIn('"%s"' % model.MOE_MAGIC.rstrip(b"\0").decode(), header)
        head = header[header.index("typedef struct {"):header.index("} MoeHead;")]
        head = head[:head.index("uint64_t exp_off")]
        count = {"uint32_t": 0, "float": 0, "uint64_t": 0}
        for line in head.splitlines():
            line = line.split("//")[0].strip()
            kind = line.split(" ")[0]
            if kind in count:
                count[kind] += len(line[len(kind):].strip(" ;").split(","))
        self.assertEqual((count["uint32_t"], count["float"], count["uint64_t"]), (22, 4, 6))
        self.assertEqual(model.MOE_HEAD.size, 8 + 22 * 4 + 4 * 4 + 6 * 8)

    def test_amount_of_memory_for_experts(self):
        least, most = memory.expert_limits(LING)
        room = lambda free, limit=0: memory.experts_room(free, limit, least, most)
        self.assertEqual(room(-GB), 100)            # 64 experts, in whole steps
        self.assertEqual(room(2 * GB + 49 * MB), 2000)
        self.assertEqual(room(9 * GB), 3950)        # all of them
        self.assertEqual(room(9 * GB, 1234), 1234)  # a fixed number, also when less would be free
        self.assertEqual(room(0, 7000), 3950)

    def test_less_at_once_more_only_after_a_calm_minute(self):
        r, reserve = memory.ExpertRoom(), 700 * MB
        r.start("k", 2000)
        tick = lambda now, free, ceiling=3000: r.tick(now, free, reserve, ceiling, 85)
        self.assertEqual(tick(0, 800 * MB), 2000)
        self.assertEqual(tick(1, 500 * MB), 1700)       # 200 missing and 100 more
        self.assertEqual(tick(3, 500 * MB), 1700)       # the engine gets time to act
        self.assertEqual(tick(8, 600 * MB), 1500)
        self.assertEqual(tick(10, 1200 * MB), 1500)     # plenty, but not for long
        self.assertEqual(tick(50, 900 * MB), 1500)      # not plenty: the minute starts again
        self.assertEqual(tick(60, 1200 * MB), 1500)
        self.assertEqual(tick(119, 1200 * MB), 1500)
        self.assertEqual(tick(120, 1200 * MB), 1850)    # up to 150 above the reserve
        self.assertEqual(tick(121, 1200 * MB), 1850)
        self.assertEqual(tick(200, 3 * GB, 1900), 1900)  # never above the ceiling
        self.assertEqual(tick(300, 3 * GB, 1900), 1900)
        self.assertEqual(tick(400, -5 * GB), 100)       # never under the least
        self.assertEqual(r.tick(500, 3 * GB, reserve, 3000, 85, grow=False), 100)
        self.assertEqual(r.tick(600, 3 * GB, reserve, 3000, 85, grow=False), 100)
        r.start("k", 3000)          # told far more than fits
        self.assertEqual(r.tick(700, 500 * MB, reserve, 3000, 85, fits=800), 800)
        self.assertEqual((r.at_most(3000), r.at_most(500)), (800, 500))

    def test_will_it_fit(self):
        m = catalog.MODELS[LING]
        base = m["ram"] + 142 * MB + (8192 + 2560) * 3600 + 700 * MB
        warn = lambda space, limit=0: memory.memory_warnings(LING, 8192, space, 700 * MB, limit).get(8192, "")
        self.assertEqual(warn(base + 2100 * MB), "")
        self.assertIn("This will be slow on this Pi", warn(base + 1900 * MB))
        self.assertIn("This will be slow on this Pi", warn(base + 100 * MB))
        self.assertIn("does not fit", warn(base + 50 * MB))
        self.assertIn("set to 500 MB", warn(base + 3 * GB, 500))
        self.assertEqual(warn(base + 3 * GB, 2500), "")
        self.assertEqual(warn(0), "")

    def test_saved_beginning_only_as_a_whole(self):
        self.assertEqual(keeper.reusable("abcd", 400, "abcdef", 0), (400, 400))
        self.assertEqual(keeper.reusable("abcd", 400, "abcx", 0), (0, 300))
        self.assertEqual(keeper.reusable("abcd", 400, "abcx"), (300, 300))     # Gemma goes back

    def test_thoughts_and_calls_of_ling(self):
        tool = {"type": "function", "function": {"name": "light", "parameters": {
            "type": "object", "properties": {"name": {"type": "string"}, "level": {"type": "integer"}}}}}
        text = ("<think>hm</think>Sure.<tool_call>light\n<arg_key>name</arg_key>\n<arg_value>5</arg_value>\n"
                "<arg_key>level</arg_key>\n<arg_value>30</arg_value>\n</tool_call>")
        for step in (1, 3, len(text)):
            calls = server.Calls({"light"}, talk=chat_ling, tool_list=[tool])
            shown = "".join(calls.feed(text[i:i + step]) for i in range(0, len(text), step))
            rest, made = calls.end()
            self.assertEqual((shown + rest, calls.thought()), ("Sure.", "hm"))
            self.assertEqual(made[0]["function"]["name"], "light")
            # "5" is a string for this tool, 30 a number
            self.assertEqual(json.loads(made[0]["function"]["arguments"]), {"name": "5", "level": 30})


class LingTest(EngineBase):
    """The app with the model that has experts, on the fake engine."""

    def setUp(self):
        self.free = 4 * GB
        self.own = 0
        patches = (mock.patch.object(state, "meminfo", lambda: (8 * GB, self.free)),
                   mock.patch.object(state, "rss_anon", lambda pid: self.own),
                   mock.patch.object(state, "psi_some10", lambda: 0.0))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        super().setUp()
        with open(os.path.join(self.app.folder, LING_GGUF), "wb") as f:
            f.write(b"ling" * 100)
        self.app.tick()
        self.wait(lambda: not self.app.converters[LING].running)
        self.wait(lambda: self.app.layers(LING) is not None)
        self.app.use_model(LING)
        self.wait(lambda: os.path.exists(self.app.converters[LING].out + ".log")
                  and self.app.engine.status()["state"] == "ready" and self.app.engine.args[2].endswith("ling-3-tiny.sme"))

    def more_files(self):
        return {LING: (("x/y", LING_GGUF, 400),)}

    def told(self):
        with open(self.app.converters[LING].out + ".log", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def requests(self):
        return [x for x in self.told() if "text" in x and "cmd" not in x]

    def rooms(self):
        return [x["mb"] for x in self.told() if x.get("cmd") == "room"]

    def started_with(self):
        options = [x for x in self.told() if "args" in x][-1]["args"]
        return int(options[options.index("-m") + 1])

    def auto(self):
        size = os.path.getsize(self.app.converters[LING].out)
        context = self.app.settings.get()["context"]
        free = self.free + self.own - 700 * MB - size - 142 * MB - (context + 2560) * 3600 - 150 * MB
        return max(100, min(3950, free // MB // 50 * 50))

    def test_prepared_without_helper_and_started_with_memory(self):
        with open(self.app.converters[LING].out, "rb") as f:
            self.assertEqual(f.read(8), b"SMELNG1\0")
            f.seek(512)
            self.assertEqual(json.loads(f.read(100).rstrip(b"\0")), [LING_GGUF, "-"])
        self.assertEqual(len(self.app.layers()), 24)
        self.assertEqual(self.started_with(), self.auto())
        self.assertNotIn("-l", self.app.command())
        self.assertNotIn("-m", self.app.command())      # a new amount does not start it again
        entry = self.app.models_status()["all"][LING]
        self.assertEqual((entry["download"], entry["experts"], entry["ready"]), (400, True, True))

    def test_request_text_sampling_and_mark(self):
        tools_ = [list_tool()]
        messages = [{"role": "system", "content": "Be brief. ü"}, {"role": "user", "content": "hi"}]
        status, data = self.ask("", messages=messages, tools=tools_, reasoning_effort="none")
        self.assertEqual(status, 200, data)
        sent = self.requests()[-1]
        head = chat_ling.beginning(messages, tools_, False)
        self.assertEqual(sent["text"], chat_ling.render(messages, tools_, False))
        self.assertEqual(sent["mark"], len(head.encode()))
        self.assertEqual(sent["text"].encode()[:sent["mark"]].decode(), head)
        self.assertEqual((sent["temp"], sent["top_p"], sent["top_k"]), (1.0, 0.95, 20))
        self.assertEqual(self.ask("hi", top_k=5, temperature=0)[0], 200)
        sent = self.requests()[-1]
        self.assertEqual((sent["top_k"], sent["temp"], "mark" in sent), (5, 0, False))
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "Hello there سلام")

    def test_tool_call_and_thought(self):
        tool_ = {"type": "function", "function": {"name": "light", "parameters": {
            "type": "object", "properties": {"name": {"type": "string"}, "level": {"type": "integer"}}}}}
        status, data = self.ask("THINK CALL", tools=[tool_])
        self.assertEqual(status, 200, data)
        message = json.loads(data)["choices"][0]["message"]
        self.assertEqual((message["content"], message["reasoning_content"]), ("Sure.", "Let me see."))
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]),
                         {"name": "5", "level": 30})

    def test_forced_call_in_the_models_form(self):
        status, data = self.ask("hi", tools=[list_tool()], tool_choice="required")
        self.assertEqual(status, 200, data)
        sent = self.requests()[-1]
        self.assertEqual(sent["choices"], chat_ling.choices_calls([list_tool()]))
        self.assertTrue(sent["text"].endswith("<think></think>"))

    def test_experts_in_log_page_and_memory(self):
        lines = []
        self.own = 3 * GB
        with mock.patch.object(state, "report", lambda kind, n: lines.append((kind, n))):
            self.assertEqual(self.ask("hi")[0], 200)
            self.wait(lambda: self.app.log and not self.app.engine.busy)
        said = dict(lines)["answer"]["experts"]
        count = min(2944, self.started_with() * MB // EXPERT)
        self.assertEqual(said, {"ram": count, "loads": 3, "mb": 4.0, "wait_s": 0.1})
        m = self.app.memory_now()
        self.assertEqual(m["experts"], count * EXPERT)
        self.assertEqual((m["room"], m["engine_own"]),
                         (self.free - m["model_resident"] + count * EXPERT, self.own - count * EXPERT))
        self.app.sample()           # the history counts them once, with the model
        point = self.app.history[-1]
        self.assertEqual((point["room"], point["model_resident"]),
                         (m["room"] - m["experts"], m["model_resident"] + m["experts"]))
        shown = self.app.state()
        self.assertEqual(shown["experts"], {"ram_mb": count * EXPERT // MB,
                                            "percent": round(100 * count / 2944), "last_mb": 4.0})
        self.own = GB                   # never more than the engine's own memory
        self.assertEqual(self.app.memory_now()["experts"], GB)
        self.app.engine.send("quiet")
        self.wait(lambda: self.app.engine.status()["state"] == "quiet")
        self.wait(lambda: self.app.room.ram == 0)

    def test_memory_short_then_free_again(self):
        self.free, self.own = 2 * GB, 3 * GB
        self.app.settings.set({"expert_mb": 1500})
        self.app.tick()
        self.wait(lambda: self.rooms() == [1500])      # while it runs, without a restart
        self.assertEqual(self.ask("hi")[0], 200)        # now the engine has said what it holds
        self.free = 510 * MB
        self.app.tick()
        self.wait(lambda: self.rooms() == [1500, 1200])
        # its own experts are room that it can give back: nothing else is short
        self.assertEqual(self.app.memory_state, "working")
        self.app.tick()
        time.sleep(0.5)
        self.assertEqual(self.rooms(), [1500, 1200])    # not the same number again
        self.free = 2 * GB
        self.app.tick()
        self.app.room.ample -= 61
        self.app.tick()
        self.wait(lambda: self.rooms() == [1500, 1200, 1500])   # the fixed number is the most
        self.assertEqual(len([x for x in self.told() if "args" in x]), 1)

    def test_new_amount_while_it_writes(self):
        self.free, self.own = 2 * GB, 3 * GB
        self.app.settings.set({"expert_mb": 1500})
        self.app.tick()
        self.wait(lambda: self.rooms() == [1500])
        job = self.app.ask({"messages": [{"role": "user", "content": "LONG"}]}, "api").job
        events = self.app.engine.follow(job)
        next(events)
        self.free = 510 * MB
        self.app.tick()
        self.wait(lambda: self.rooms() == [1500, 1200])
        self.assertTrue(self.app.engine.busy)
        events.close()

    def test_setting(self):
        self.assertEqual(self.app.settings.get()["expert_mb"], 0)
        for bad in (-1, 7001, 1.5, "100"):
            with self.assertRaises(ValueError):
                self.app.settings.set({"expert_mb": bad})
        with open(os.path.join(HERE, "..", "small_moe", "config.yaml")) as f:
            config = f.read()
        self.assertIn("  expert_mb: 0\n", config)
        self.assertIn("  expert_mb: int(0,7000)\n", config)
        with open(os.path.join(HERE, "..", "small_moe", "translations", "en.yaml")) as f:
            self.assertIn("name: Memory for the model (MB)", f.read())
        with open(os.path.join(HERE, "..", "small_moe", "app", "static", "index.html")) as f:
            self.assertIn('name="expert_mb"', f.read())

    def test_saved_beginning_read_with_a_mark(self):
        self.app.engine.settle = 0.1
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(self.ask("", messages=messages, tools=[list_tool()])[0], 200)
        self.wait(lambda: self.app.keeper.note is not None and self.app.keeper.valid())
        read, save = self.told()[-2:]
        head = chat_ling.beginning(messages, [list_tool()], True)
        self.assertEqual((read["text"], read["max"], read["mark"], save["cmd"]),
                         (head, 1, len(head.encode()), "save"))
        self.assertEqual(self.app.keeper.note["talk"], "chat_ling")
        # another kind of model is never given this text
        self.app.use_model(D)
        self.wait(lambda: self.app.running_model() == D)
        self.assertIsNone(self.app.keeper.due())

    def test_queued_request_of_a_model_that_is_gone_is_refused(self):
        job = self.app.engine.submit({"text": "x", "max": 1, "stop": []}, "api", model=MOBILE, named=True)
        self.assertEqual(list(self.app.engine.follow(job)), [("error", "The model was changed. Ask again.")])

    def test_word_lists_and_core_test_and_removal(self):
        self.assertEqual(self.app.gguf(), os.path.join(self.app.folder, GGUF))
        talk, more = self.app._test_talk()
        self.assertEqual((talk, more["talk"]), (chat_ling, "chat_ling"))
        out = self.app.converters[LING].out
        with open(out + ".use", "wb") as f:
            f.write(b"used")
        self.app.use_model(D)
        self.wait(lambda: self.app.engine.args[2].endswith("gemma.sme"))
        on_card = 400 + os.path.getsize(out) + 4
        self.assertEqual(self.app.model_bytes_on_card(LING), on_card)
        self.app.remove_model(LING)
        for path in (out, out + ".use", os.path.join(self.app.folder, LING_GGUF)):
            self.assertFalse(os.path.exists(path))
        self.assertTrue(os.path.exists(os.path.join(self.app.folder, HELPER)))


    def cmds(self):
        """The commands of the program that runs now; "start" first, a request as "text"."""
        told = self.told()
        first = max(i for i, x in enumerate(told) if "args" in x)
        return ["start"] + [x.get("cmd") or "text" for x in told[first + 1:]]

    def gone_to_gemma_and_back(self, free):
        self.app.use_model(D)
        self.wait(lambda: self.app.engine.args[2].endswith("gemma.sme") and self.app.engine.pid())
        starts = len([x for x in self.told() if "args" in x])
        self.free = free
        self.app.use_model(LING)
        self.wait(lambda: len([x for x in self.told() if "args" in x]) > starts)

    def test_memory_that_others_took_while_nothing_is_held(self):
        first = self.started_with()
        self.app.engine.send("quiet")
        self.wait(lambda: self.app.engine.status()["state"] == "quiet")
        self.free = 2200 * MB
        self.app.tick()
        self.assertLess(self.auto(), first)
        self.assertEqual(self.ask("hi")[0], 200)
        self.assertEqual(self.rooms(), [self.auto()])
        cmds = self.cmds()
        self.assertLess(cmds.index("room"), cmds.index("wake"))     # told before it loads
        self.gone_to_gemma_and_back(1900 * MB)
        self.assertEqual(self.started_with(), self.auto())

    def test_short_memory_while_little_is_loaded(self):
        self.assertGreater(self.started_with(), 2500)
        self.free, self.own = 300 * MB, GB          # far less loaded than told
        self.app.tick()
        self.wait(self.rooms)
        self.assertEqual(self.rooms(), [self.auto()])

    def test_loaded_in_the_background_is_heard(self):
        self.app.engine.send("preload")
        self.wait(lambda: self.app.room.ram == min(2944, self.started_with() * MB // EXPERT))

    def test_loaded_again_after_every_start(self):
        def woken(starts):
            def look():
                self.app.tick()
                return len([x for x in self.told() if "args" in x]) == starts and "wake" in self.cmds()
            self.wait(look)

        woken(1)
        self.app.set_settings({"context": 16384})
        woken(2)
        with mock.patch("builtins.print"):
            os.kill(self.app.engine.pid(), signal.SIGKILL)
            woken(3)
        self.app._trial = False
        self.app.engine.fails, self.app._preloaded = state.STARTS, None     # loading may be what ends it
        self.app.tick()
        self.assertIsNone(self.app._preloaded)

    def test_a_new_word_list_does_not_start_it_again(self):
        for _ in range(2):
            self.assertTrue(self.app.wordlists.build(["latin"], "", True))
            self.app.wordlists.thread.join(10)
            self.app.tick()
            time.sleep(0.3)
            self.app.tick()
        time.sleep(0.3)
        self.assertEqual(len([x for x in self.told() if "args" in x]), 1)

    def test_delete_waits_for_the_engines_last_file(self):
        self.app.remove_model(LING)
        time.sleep(0.3)
        self.assertFalse([f for f in os.listdir(self.app.folder) if f.startswith("ling") and not f.endswith(".log")])
        self.assertEqual(self.app.model_bytes_on_card(LING), 0)


if __name__ == "__main__":
    unittest.main()
