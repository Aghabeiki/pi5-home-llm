"""The two engine programs: what each is given and can do, and the app with Google's model (a stand-in)."""
import json
import os
import shutil
import tempfile
import unittest
from collections import namedtuple
from http.server import ThreadingHTTPServer
from unittest import mock

import test_app as T  # noqa: E402  (not "from": its tests must not run again here)
from test_app import MB, catalog, server, state

import engines  # noqa: E402

D, GOOGLE, LING = T.D, "gemma-4-e2b-google", "ling-3-tiny"
STORED = catalog.MODELS[GOOGLE]["stored"]
CACHE = catalog.MODELS[GOOGLE]["prepared"]
BYTES = os.urandom(MB + 9)
STAND_IN = (T.FAKE, "google")
LIGHT = T.LIGHT


def served():
    """The Google model's file at the stand-in server of the app tests."""
    return mock.patch.dict(T.SERVED, {"/k/l/": (STORED, BYTES)})


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.own = engines.Own(self.dir, "/x/sme")
        self.google = engines.Google(self.dir, ["py", "run.py"])

    def at(self, *names):
        return os.path.join(self.dir, *names)

    def write(self, name, data):
        with open(self.at(name), "wb") as f:
            f.write(data)

    def test_every_model_has_an_engine(self):
        for name, m in catalog.MODELS.items():
            self.assertIs(engines.of(name), engines.KINDS[m["engine"]])
        self.assertEqual([n for n in catalog.MODELS if engines.of(n) is engines.Google], [GOOGLE])

    def test_what_they_can_do(self):
        own, google = engines.Own, engines.Google
        self.assertEqual((own.label, google.label), ("", "Google engine"))
        for what in ("forms", "knobs", "word_lists", "saves"):
            self.assertEqual((getattr(own, what), getattr(google, what)), (True, False), what)
        self.assertEqual([n for n in catalog.MODELS if engines.of(n).takes_words(n)],
                         [D, "gemma-4-e2b-mobile", "gemma-4-e4b"])
        self.assertFalse(self.google.takes_words(GOOGLE))

    def test_our_engines_arguments(self):
        for name in (D, "gemma-4-e2b-mobile", "gemma-4-e4b", LING):
            m = catalog.MODELS[name]
            helper = self.at(m["helper"][1]) if m["helper"] else "-"
            self.assertEqual(self.own.prepare(name),
                             ["/x/sme", "convert", self.at(m["stored"]), helper, self.at(m["prepared"])])
            args = ["/x/sme", "run", self.at(m["prepared"]), "-t", "0", "-c", "4096"]
            self.assertEqual(self.own.program(name, 4096, None), (name, args, "-m"))
            if name != LING:
                args += ["-l", "/w.txt"]
            self.assertEqual(self.own.program(name, 4096, "/w.txt"), (name, args, "-m"))

    def test_googles_arguments(self):
        source, cache = self.at(STORED), self.at(CACHE)
        self.assertEqual(CACHE, STORED + ".cache")
        self.assertEqual(self.google.prepare(GOOGLE), ["py", "run.py", "prepare", source, cache])
        self.assertEqual(self.google.program(GOOGLE, 8192, "/w.txt"),
                         (GOOGLE, ["py", "run.py", "run", source, cache, "-c", "8192"], None))
        self.assertEqual(engines.GOOGLE_RUN[:2], ("python3", "-u"))
        self.assertTrue(engines.GOOGLE_RUN[2].endswith(os.path.join("app", "google_run.py")))

    def test_googles_note(self):
        self.assertIsNone(self.google.look(GOOGLE))                     # nothing there
        self.write(STORED, b"model")
        os.mkdir(self.at(CACHE))
        self.assertIsNone(self.google.look(GOOGLE))                     # no note
        st = os.stat(self.at(STORED))
        good = {"version": engines.GOOGLE_VERSION, "size": st.st_size, "mtime_ns": st.st_mtime_ns}

        def look(note):
            with open(self.at(CACHE, "ready.json"), "w") as f:
                f.write(note if isinstance(note, str) else json.dumps(note))
            return self.google.look(GOOGLE)

        self.assertEqual(look(good), ((st.st_mtime_ns, st.st_size), None))
        for old in (dict(good, version="0.20.0"), dict(good, size=1), dict(good, mtime_ns=1), {}):
            self.assertIsNone(look(old), old)
        for broken in ("", "{", "[1]", "null"):
            self.assertIsNone(look(broken), broken)
        look(good)
        os.remove(self.at(STORED))
        self.assertIsNone(self.google.look(GOOGLE))

    def test_googles_mapped_files(self):
        os.mkdir(self.at(CACHE))
        for name in ("a.xnnpack_cache", "ready.json"):
            self.write(os.path.join(CACHE, name), b"12345")
        self.write(STORED, b"model")
        self.assertEqual(self.google.mapped(GOOGLE), (self.at(STORED), self.at(CACHE, "a.xnnpack_cache")))
        ram = catalog.MODELS[GOOGLE]["ram"]
        self.assertEqual((self.google.in_ram(GOOGLE, 3 * ram), self.google.in_ram(GOOGLE, 5)), (ram, 5))
        self.assertEqual(self.own.in_ram(D, 3 * catalog.MODELS[D]["ram"]), 3 * catalog.MODELS[D]["ram"])
        self.assertEqual(engines.size(self.at(CACHE)), 10)
        engines.remove(self.at(CACHE))
        engines.remove(self.at(CACHE))
        self.assertFalse(os.path.exists(self.at(CACHE)))

    def test_versions(self):
        self.assertIsNone(self.own.version())
        self.own.sme = T.FAKE
        self.assertEqual(len(self.own.version()), 64)
        self.assertEqual(self.own.code(), int(self.own.version()[:8], 16))
        self.assertEqual((self.google.version(), self.google.code()), ("0.21.0", 21000))
        with open(os.path.join(T.HERE, "..", "small_moe", "Dockerfile")) as f:
            self.assertIn(engines.GOOGLE_VERSION, f.read())


class GoogleAppTest(T.EngineBase):
    """The default model is on the card, Google's is on a server."""
    PAGE = {"X-Small-Moe": "1"}

    def more(self):
        T.Fake.sha, T.Fake.cut, T.Fake.ranges = None, 0, []
        self.web = T.serve(ThreadingHTTPServer(("127.0.0.1", 0), T.Fake))
        usage = namedtuple("u", "total used free")
        for patch in (mock.patch.object(shutil, "disk_usage", return_value=usage(0, 0, 100 * T.GB)), served()):
            patch.start()
            self.addCleanup(patch.stop)
        return {"host": "http://127.0.0.1:%d" % self.web.server_port, "google": STAND_IN}

    def more_files(self):
        return {GOOGLE: (("k/l", STORED, len(BYTES)),)}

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

    def running(self, name):
        def runs():
            program = self.app.engine.program
            return (program and program.model == name and self.app.engine.pid()
                    and self.app.engine.status()["state"] == "ready"
                    and os.path.exists(self.app.converters[name].out + ".log"))
        self.tick_until(runs)

    def get(self):
        self.assertEqual(self.post("/api/model/download", {"model": GOOGLE})[0], 200)
        self.tick_until(lambda: self.app.ready(GOOGLE))

    def use(self, name=GOOGLE):
        if not self.app.ready(name):
            self.get()
        self.assertEqual(self.post("/api/model/use", {"model": name})[0], 200)
        self.running(name)

    def told_to_google(self):
        with open(self.app.converters[GOOGLE].out + ".log", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def state(self):
        return json.loads(self.request(self.port, "/api/state", None)[1])

    def refused(self, **more):
        status, data = self.ask("hi", **more)
        self.assertEqual(status, 400, data)
        return json.loads(data)["error"]["message"]

    def test_download_prepare_and_ask(self):
        self.get()
        out = self.app.converters[GOOGLE].out
        self.assertEqual(out, os.path.join(self.app.folder, CACHE))
        self.assertIn("ready.json", os.listdir(out))
        self.assertIsNone(self.app.look(GOOGLE).layers)              # ready although they are unknown
        self.assertEqual(self.app.in_use(), D)
        status, data = self.ask("hi", model=GOOGLE)
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["model"], GOOGLE)
        log = self.told_to_google()
        self.assertEqual(log[0], {"args": ["-c", "8192"]})      # no room for experts, no word list
        sent = [x for x in log if "text" in x and "cmd" not in x]
        self.assertEqual(len(sent), 1)
        self.assertNotIn("try", sent[0])
        self.assertNotIn("room", [x.get("cmd") for x in log])

    def test_switching_there_and_back(self):
        self.use()
        self.assertEqual(self.app.running_model(), GOOGLE)
        self.assertEqual(self.ask("hi")[0], 200)
        self.use(D)
        status, data = self.ask("hi", sme_try={"cap": 2})
        self.assertEqual(status, 200, data)
        self.use()
        self.assertEqual(self.ask("hi")[0], 200)

    def test_deleting_takes_the_folder(self):
        self.use()
        folder = self.app.folder
        on_card = self.state()["models"]["all"][GOOGLE]["on_card"]
        self.assertEqual(on_card, len(BYTES) + engines.size(self.app.converters[GOOGLE].out))
        self.assertGreater(on_card, len(BYTES) + 5000)
        self.assertEqual(self.post("/api/model/remove", {"model": GOOGLE})[0], 200)
        self.assertFalse({STORED, CACHE} & set(os.listdir(folder)))
        self.assertEqual(self.app.in_use(), D)
        self.running(D)

    def test_forms_and_try_are_refused(self):
        self.use()
        tools = {"tools": [LIGHT]}
        schema = {"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {}}}}
        for more in (dict(tools, tool_choice="required"),
                     dict(tools, tool_choice={"type": "function", "function": {"name": "light"}}),
                     {"response_format": schema}):
            self.assertIn("cannot be held to a form", self.refused(**more), more)
        self.assertIn("sme_try", self.refused(sme_try={"cap": 2}))
        for more in ({}, tools, dict(tools, tool_choice="auto"), dict(tools, tool_choice="none"),
                     {"response_format": {"type": "text"}}):
            self.assertEqual(self.ask("hi", **more)[0], 200, more)
        for more in (dict(tools, tool_choice="required"), {"response_format": schema}, {"sme_try": {"cap": 2}}):
            status, data = self.ask("hi", model=D, **more)
            self.assertEqual(status, 200, data)

    def test_about(self):
        self.get()
        port = self.server(server.Api)
        rows = {r["id"]: r for r in json.loads(self.request(port, "/v1/models", None)[1])["data"]}
        ours, theirs = (set(rows[n]["supported_parameters"]) for n in (D, GOOGLE))
        self.assertEqual(ours - theirs, {"response_format"})
        self.assertLess(theirs, ours)
        self.assertEqual(rows[GOOGLE]["context_length"], 8192)

    def test_what_it_does_not_have(self):
        self.use()
        self.assertNotIn(GOOGLE, self.app.keepers)
        self.assertIsNone(self.app.keeper)
        self.assertEqual(self.app.knobs(), {})
        status, data = self.post("/api/cores/test", {})
        self.assertEqual(status, 400)
        self.assertIn("no core settings", data["error"])
        self.app.tick()
        s = self.state()
        self.assertEqual((s["toollist"], s["layers"], s["experts"]), (None, None, None))
        self.assertEqual(s["engine"]["state"], "ready")
        for key in ("memory", "cost", "models", "wordlists", "cores", "history"):
            self.assertIn(key, s)
        ours, theirs = s["models"]["all"][D], s["models"]["all"][GOOGLE]
        self.assertEqual((ours["engine"], ours["knobs"], ours["word_list"]), ("", True, True))
        self.assertEqual((theirs["engine"], theirs["knobs"], theirs["word_list"]), ("Google engine", False, False))
        self.use(D)
        self.assertIsNotNone(self.state()["toollist"])

    def test_longest_chat(self):
        self.assertEqual([n for n, _ in catalog.contexts(GOOGLE)], [2048, 4096, 8192, 16384, 32768])
        self.assertEqual(dict(catalog.contexts(GOOGLE))[32768], 3 * 10 ** 8 + 32768 * 48000)
        self.app.settings.set({"context": 131072})
        self.use()
        self.assertEqual(self.app.command().args[-2:], ["-c", "32768"])

    def test_memory_of_the_model(self):
        self.use()
        with mock.patch.dict(catalog.MODELS[GOOGLE], ram=5000), \
                mock.patch.object(state, "meminfo", return_value=(8 * T.GB, 4 * T.GB)):
            self.app._resident = (0.0, None, 0, None)
            self.assertEqual(self.app.memory_now()["model_resident"], 5000)
        with mock.patch.object(state, "meminfo", return_value=(8 * T.GB, 4 * T.GB)):
            self.app._resident = (0.0, None, 0, None)
            resident = self.app.memory_now()["model_resident"]
        self.assertTrue(0 < resident <= catalog.MODELS[GOOGLE]["ram"], resident)

    def test_debug_log_first_line(self):
        self.use()
        first = self.app.debug_start()
        self.assertEqual((first["model"], first["engine"]), (GOOGLE, 21000))
        self.assertIn("model_mb", first)

    def test_a_note_of_another_package_is_not_ready(self):
        with mock.patch.dict(os.environ, FAKE_GOOGLE_VERSION="0.1.0"), mock.patch("builtins.print"):
            self.assertEqual(self.post("/api/model/download", {"model": GOOGLE})[0], 200)
            self.tick_until(lambda: self.app.converters[GOOGLE].error)
        self.assertFalse(self.app.ready(GOOGLE))
        self.assertEqual(self.post("/api/model/prepare", {"model": GOOGLE})[0], 200)
        self.tick_until(lambda: self.app.ready(GOOGLE))

    def test_an_updated_package_prepares_again(self):
        self.get()
        with mock.patch.object(engines, "GOOGLE_VERSION", "0.22.0"), \
                mock.patch.dict(os.environ, FAKE_GOOGLE_VERSION="0.22.0"):
            self.assertFalse(self.app.ready(GOOGLE))
            self.tick_until(lambda: self.app.ready(GOOGLE))


if __name__ == "__main__":
    unittest.main()
