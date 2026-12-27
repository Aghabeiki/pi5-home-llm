"""The two web servers: what a program or the page gets when a request is refused, too large, slow or broken."""
import contextlib
import http.client
import io
import json
import os
import unittest
from unittest import mock

import test_app
from test_app import server

TOO_LONG = "too many words for the context"
SECRET = " ".join(("private", "words"))       # not as one text in any source line of a traceback
CHAT = {"Content-Type": "application/json", "X-Small-Moe": "1"}


class ApiBase(test_app.EngineBase):
    def events(self, *events):
        """What the engine answers, in place of the fake engine's words."""
        def follow(job, gone=None):
            yield from events
        return mock.patch.object(self.app.engine, "follow", follow)

    def send(self, handler, path, body, headers=None, **more):
        """(status, text) for a body given as bytes or pieces."""
        c = http.client.HTTPConnection("127.0.0.1", self.server(handler), timeout=10)
        c.request("POST", path, body, headers or {"Content-Type": "application/json"}, **more)
        r = c.getresponse()
        out = r.status, r.read().decode()
        c.close()
        return out

    def question(self, **more):
        return json.dumps(dict({"messages": [{"role": "user", "content": "Hi"}]}, **more)).encode()


class RefusedTest(ApiBase):
    def test_a_chat_too_long_is_the_requests_fault(self):
        with self.events(("refused", TOO_LONG)):
            status, data = self.ask("Hi")
        error = json.loads(data)["error"]
        self.assertEqual((status, error["type"], error["code"]),
                         (400, "invalid_request_error", "context_length_exceeded"))

    def test_another_refusal(self):
        with self.events(("refused", "choices: too many ways on at once")):
            status, data = self.ask("Hi")
        self.assertEqual((status, json.loads(data)["error"]["code"]), (400, 400))

    def test_in_a_stream(self):
        with self.events(("refused", TOO_LONG)):
            data = self.ask("Hi", stream=True)[1]
        self.assertIn('"type": "invalid_request_error", "code": "context_length_exceeded"', data)
        self.assertTrue(data.endswith("data: [DONE]\n\n"))

    def test_in_the_pages_chat(self):
        with self.events(("wait", None), ("refused", TOO_LONG)):
            data = self.send(server.Dashboard, "/api/chat", self.question(), CHAT)[1]
        self.assertEqual([json.loads(x) for x in data.splitlines()], [{}, {"error": TOO_LONG}])


class PageChatTest(ApiBase):
    def test_done_names_the_model_that_answered(self):
        data = self.send(server.Dashboard, "/api/chat", self.question(), CHAT)[1]
        self.assertEqual(json.loads(data.splitlines()[-1])["done"]["model"], "gemma-4-e2b")


class WaitTest(ApiBase):
    DONE = ("done", {"n": 1, "prompt_n": 3})

    def test_a_quiet_stream_gets_a_comment(self):
        with self.events(("wait", None), ("text", "Hi"), self.DONE):
            data = self.ask("Hi", stream=True)[1]
        self.assertIn("\n\n: wait\n\ndata: ", data)

    def test_one_answer_is_only_the_answer(self):
        with self.events(("wait", None), ("text", "Hi"), self.DONE):
            status, data = self.ask("Hi")
        self.assertEqual((status, json.loads(data)["choices"][0]["message"]["content"]), (200, "Hi"))


class UnexpectedTest(ApiBase):
    def failing(self, handler, path, headers):
        out = io.StringIO()
        with mock.patch.object(self.app, "ask", side_effect=TypeError(SECRET)), \
                contextlib.redirect_stdout(out):
            status, data = self.send(handler, path, self.question(), headers)
        self.assertEqual(status, 500)
        self.assertIn("request failed: TypeError", out.getvalue())
        self.assertIn("server.py", out.getvalue())
        self.assertNotIn(SECRET, out.getvalue() + data)
        return json.loads(data)["error"]

    def test_api(self):
        self.assertEqual(self.failing(server.Api, "/v1/chat/completions", None)["type"], "server_error")

    def test_dashboard(self):
        self.assertTrue(self.failing(server.Dashboard, "/api/chat", CHAT))

    def test_after_the_head_nothing_more_is_sent(self):
        def follow(job, gone=None):
            raise KeyError(SECRET)
            yield
        out = io.StringIO()
        with mock.patch.object(self.app.engine, "follow", follow), contextlib.redirect_stdout(out):
            status, data = self.ask("Hi", stream=True)
        self.assertEqual(status, 200)
        self.assertNotIn("HTTP/", data)
        self.assertIn("request failed: KeyError", out.getvalue())
        self.assertNotIn(SECRET, out.getvalue())


class BodyTest(ApiBase):
    def test_too_large_reaches_the_sender(self):
        big = b" " * (server.LONGEST + 10 ** 6)
        for handler, path, headers, status in (
                (server.Api, "/v1/chat/completions", None, 413),
                (server.Api, "/v1/chat/completions", {"Content-Type": "text/plain"}, 415),
                (server.Api, "/v1/nothing", None, 404),
                (server.Dashboard, "/api/chat", CHAT, 413),
                (server.Dashboard, "/api/chat", {"Content-Type": "application/json"}, 403)):
            self.assertEqual(self.send(handler, path, big, headers)[0], status, (path, status))

    def test_the_pages_chat_takes_a_long_chat(self):
        long = self.question(messages=[{"role": "user", "content": "word " * 200000}])
        self.assertEqual(self.send(server.Dashboard, "/api/chat", long, CHAT)[0], 200)

    def chunked(self, pieces):
        headers = {"Content-Type": "application/json", "Transfer-Encoding": "chunked"}
        return self.send(server.Api, "/v1/chat/completions", iter(pieces), headers, encode_chunked=True)

    def test_chunked(self):
        body = self.question()
        status, data = self.chunked([body[:7], body[7:]])
        self.assertEqual(status, 200, data)

    def test_chunked_too_large(self):
        self.assertEqual(self.chunked([b" " * 10 ** 6] * 5)[0], 413)

    def test_broken_chunks(self):
        headers = {"Content-Type": "application/json", "Transfer-Encoding": "chunked"}
        for body in (b"zz\r\n{}\r\n0\r\n\r\n", b"2\r\n{}xx0\r\n\r\n", b"-2\r\n{}\r\n0\r\n\r\n"):
            self.assertEqual(self.send(server.Api, "/v1/chat/completions", body, headers)[0], 400, body)


class ConfigTest(unittest.TestCase):
    def test_home_assistant_knows_the_longest_short_answer(self):
        with open(os.path.join(test_app.HERE, "..", "small_moe", "config.yaml"), encoding="utf-8") as f:
            self.assertIn("\n  short_answer: str(0,100)\n", f.read())


if __name__ == "__main__":
    unittest.main()
