"""The dashboard (only Home Assistant ingress may connect) and the optional API.

The API listens on its own port. Home Assistant publishes it only when a port
number is set for it in the app's network settings.
"""
import json
import os
import re
import secrets
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import catalog
import cost
import tools
from engine import Unavailable
from state import App

INGRESS = "172.30.32.2"
MODEL = "gemma-4-e2b"
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
FILES = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
         "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}


class Calls:
    """Holds back text that may be the start of a tool call."""

    def __init__(self, names, forced=False, tool_list=(), repair=None):
        self.names, self.forced, self.tools, self.repair = names, forced, tool_list, repair
        self.text, self.shown = "", 0

    def feed(self, piece):
        """The new text that is safe to show."""
        self.text += piece
        if not self.names:
            end = len(self.text)
        else:
            end = self.text.find(tools.CALL)
            if end < 0:
                end = len(self.text)
                for n in range(min(len(tools.CALL) - 1, end), 0, -1):
                    if self.text.endswith(tools.CALL[:n]):
                        end -= n
                        break
        out, self.shown = self.text[self.shown:end], max(self.shown, end)
        return out

    def end(self):
        """(the rest of the plain text, tool calls in OpenAI's shape)."""
        rest = self.text[self.shown:]
        if not self.names:
            return rest, []
        forced, at = self.forced, rest.find(tools.CALL)
        plain, calls = tools.parse_calls(rest, self.names, forced)
        if self.repair and at >= 0:
            good = [(n, m) for n, m in ((n, tools.mend(n, a, self.tools)) for n, a in calls) if m is not None]
            if good:
                calls, plain = good, plain.split(tools.CALL)[0]
            else:                   # ask again, for the tool the model chose
                chosen = re.match(r"call:([A-Za-z0-9_.-]+)", rest[at + len(tools.CALL):])
                second = self.repair(self.text[:self.shown + at], chosen and chosen.group(1))
                _, fixed = tools.parse_calls(second, self.names, True)
                if fixed:
                    plain, calls = rest[:at], fixed
        rest = plain
        return rest, [{"id": "call_" + secrets.token_hex(12), "type": "function",
                       "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                      for name, args in calls]


def allowed(address, dev):
    return address == ("127.0.0.1" if dev else INGRESS)


class Base(BaseHTTPRequestHandler):
    app = None
    dev = False
    timeout = 30
    server_version = "Pi5HomeLLM"
    sys_version = ""

    def log_message(self, *args):
        pass

    def head(self, code, kind, length=None):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'")
        self.end_headers()

    def reply(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.head(code, kind, len(body))
        self.wfile.write(body)

    def path_only(self):
        return re.sub("/+", "/", self.path.split("?", 1)[0])

    def read_body(self, limit):
        """The JSON object sent, or None after an error answer."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 <= length <= limit:
                self.fail(413, "too large")
                return None
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("not an object")
            return body
        except (ValueError, RecursionError):
            self.fail(400, "bad request")
            return None

    def fail(self, code, message):
        self.reply(code, {"error": message})

    def gone(self):
        """True when the other side has closed the connection."""
        try:
            if not select.select([self.connection], [], [], 0)[0]:
                return False
            return not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def send_line(self, data):
        self.wfile.write(data.encode())
        self.wfile.flush()


class Dashboard(Base):
    def do_GET(self):
        if not allowed(self.client_address[0], self.dev):
            return self.fail(403, "not allowed")
        path = self.path_only()
        if path == "/api/state":
            return self.reply(200, self.app.state())
        if path in FILES:
            name, kind = FILES[path]
            with open(os.path.join(STATIC, name), "rb") as f:
                return self.reply(200, f.read(), kind)
        self.fail(404, "not found")

    def do_POST(self):
        if not allowed(self.client_address[0], self.dev):
            return self.fail(403, "not allowed")
        if self.headers.get("X-Small-Moe") != "1":
            return self.fail(403, "missing header")
        path, app = self.path_only(), self.app
        body = self.read_body(512 * 1024 if path == "/api/chat" else 64 * 1024)
        if body is None:
            return
        if path == "/api/chat":
            return self.chat(body)
        actions = {"/api/download/start": app.start_download,
                   "/api/download/stop": app.stop_download,
                   "/api/model/delete": app.delete_model,
                   "/api/model/use": lambda: app.use_model(body.get("model")),
                   "/api/model/remove": lambda: app.remove_model(body.get("model")),
                   "/api/convert/start": app.convert_again,
                   "/api/test/start": app.start_pi_test,
                   "/api/cores/test": app.start_cores,
                   "/api/cores/use": app.use_cores,
                   "/api/debug": lambda: app.set_debug(body.get("on")),
                   "/api/wake": app.wake,
                   "/api/wordlist/build": lambda: app.wordlists.build(body.get("scripts"),
                                                                      body.get("extra", ""),
                                                                      body.get("use") is True),
                   "/api/cost/reset": app.reset_cost,
                   "/api/settings": lambda: app.set_settings(body)}
        if path not in actions:
            return self.fail(404, "not found")
        try:
            if app.demo and path != "/api/settings":    # made-up data: nothing is changed
                done = False
            else:
                done = actions[path]() is not False
        except ValueError as e:
            return self.fail(400, str(e))
        except OSError as e:
            return self.fail(500, e.strerror or str(e))
        self.reply(200, {"ok": done, "demo": bool(app.demo)})

    def chat(self, body):
        """Answer as JSON lines: {"text":..}..., then {"done":..} or {"error":..}."""
        def line(data):
            self.send_line(json.dumps(data) + "\n")

        if self.app.demo:
            self.head(200, "application/x-ndjson")
            line({"text": self.app.demo.ANSWER})
            return line({"done": {}})
        try:
            job = self.app.ask({"messages": body.get("messages")}, "chat").job
        except ValueError as e:
            return self.fail(400, str(e))
        except Unavailable as e:
            return self.fail(503, str(e))
        self.head(200, "application/x-ndjson")
        events = self.app.engine.follow(job, self.gone)
        try:
            for kind, value in events:
                line({kind: value})
        except OSError:
            pass        # the page was closed
        finally:
            events.close()      # stops the engine if the answer is not finished


class Api(Base):
    """OpenAI-style API, no key. A JSON content type is required, so that a web
    page of another site cannot use it from a visitor's browser."""

    def fail(self, code, message):
        kind = "invalid_request_error" if code < 500 else "server_error"
        self.reply(code, {"error": {"message": message, "type": kind, "code": code}})

    def api_path(self):
        """The path without "/v1": some programs leave it out of the address."""
        path = self.path_only()
        return path[3:] if path.startswith("/v1/") else path

    def about(self):
        """The model and its limits. There is no standard for the limits, so the
        names used by OpenRouter (context_length, pricing, ...) and vLLM (max_model_len)."""
        context = self.app.settings.get()["context"]
        answer = context // 4           # longer ones are allowed; this leaves room for the question
        out = {"id": MODEL, "object": "model", "created": self.app.model_time(), "owned_by": "local",
                "name": catalog.MODELS[self.app.active()]["name"],
                "context_length": context, "max_model_len": context, "max_completion_tokens": answer,
                "top_provider": {"context_length": context, "max_completion_tokens": answer},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["max_tokens", "temperature", "top_p", "top_k", "stop",
                                         "tools", "tool_choice", "response_format"]}
        prices = self.app.word_prices()             # of one word; None without a price
        if prices:
            out["pricing"] = {"prompt": prices[0], "completion": prices[1], "input_cache_read": "0"}
        return out

    def do_GET(self):
        if self.api_path() == "/models":
            return self.reply(200, {"object": "list", "data": [self.about()]})
        if self.api_path() == "/models/" + MODEL:
            return self.reply(200, self.about())
        self.fail(404, "not found")

    def do_POST(self):
        if self.api_path() != "/chat/completions":
            return self.fail(404, "not found")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self.fail(415, "Content-Type must be application/json.")
        body = self.read_body(4 << 20)      # the longest chat, also with \u signs
        if body is None:
            return
        if self.app.demo:
            return self.fail(503, "Demo mode: no model is running.")
        if body.get("functions"):
            return self.fail(400, "\"functions\" is not supported; send \"tools\".")
        if body.get("n") not in (None, 1):
            return self.fail(400, "Only one answer per request (n = 1).")
        try:
            asked = self.app.ask(body, "api")
        except ValueError as e:
            return self.fail(400, str(e))
        except Unavailable as e:
            return self.fail(503, str(e))
        events = self.app.engine.follow(asked.job, self.gone)
        repair, spent = None, []
        if asked.again:
            def repair(before, name):
                return self.app.repair(asked, before, name, self.gone, spent)
        try:
            self.answer(body, events, asked.job, asked.limit,
                        Calls(asked.names, asked.forced, asked.tools, repair), asked.confirm, spent)
        except OSError:
            pass                # the client left
        finally:
            events.close()      # stops the engine if the answer is not finished

    def answer(self, body, events, job, limit, calls, confirm, spent):
        base = {"id": "chatcmpl-%d-%d" % (time.time(), job.fields["id"]),
                "created": int(time.time()), "model": MODEL}
        context = self.app.settings.get()["context"]

        def usage(done):
            n, prompt = done.get("n", 0), done.get("prompt_n", 0)
            out = {"prompt_tokens": prompt, "completion_tokens": n, "total_tokens": prompt + n,
                   "prompt_tokens_details": {"cached_tokens": min(prompt, done.get("cached_n", 0))}}
            price = self.app.answer_cost(cost.seconds_of(done) + sum(spent))
            if price is not None:
                out["cost"] = price
            return out

        def reason(done, called):       # the engine also ends an answer when the chat memory is full
            most = min(limit, context - done.get("prompt_n", 0))
            return "tool_calls" if called else "length" if done.get("n", 0) >= most else "stop"

        if not body.get("stream"):
            text = []
            for kind, value in events:
                if kind == "text":
                    text.append(calls.feed(value))
                elif kind == "error":
                    return self.fail(500, value)
                else:
                    rest, made = calls.end()
                    content = "".join(text) + rest
                    if not made and not content.strip() and reason(value, made) == "stop":
                        content = confirm or content
                    message = {"role": "assistant", "content": content}
                    if made:
                        message.update(content=content or None, tool_calls=made)
                    return self.reply(200, dict(base, object="chat.completion", usage=usage(value),
                                                choices=[{"index": 0, "message": message,
                                                          "finish_reason": reason(value, made)}]))
            return

        def event(data):
            self.send_line("data: %s\n\n" % json.dumps(data))

        def chunk(delta, finish=None):
            event(dict(base, object="chat.completion.chunk",
                       choices=[{"index": 0, "delta": delta, "finish_reason": finish}]))

        self.head(200, "text/event-stream")
        chunk({"role": "assistant", "content": ""})
        for kind, value in events:
            if kind == "text":
                shown = calls.feed(value)
                if shown:
                    chunk({"content": shown})
            elif kind == "error":
                event({"error": {"message": value, "type": "server_error"}})
            else:
                rest, made = calls.end()
                if not made and not calls.text.strip() and reason(value, made) == "stop":
                    rest = confirm or rest
                if rest:
                    chunk({"content": rest})
                for i, call in enumerate(made):     # name first, then the arguments
                    f = call["function"]
                    chunk({"tool_calls": [dict(call, index=i, function={"name": f["name"], "arguments": ""})]})
                    chunk({"tool_calls": [{"index": i, "function": {"arguments": f["arguments"]}}]})
                chunk({}, reason(value, made))
                options = body.get("stream_options")
                if isinstance(options, dict) and options.get("include_usage"):
                    event(dict(base, object="chat.completion.chunk", choices=[], usage=usage(value)))
        self.send_line("data: [DONE]\n\n")


def make_server(app, address, dev, handler=Dashboard):
    bound = type("Bound", (handler,), {"app": app, "dev": dev})
    return ThreadingHTTPServer(address, bound)


def main():
    dev = os.environ.get("DEV") == "1"
    data = os.environ.get("DATA_DIR") or ("/tmp/small_moe-data" if dev else "/data")
    app = App(data, demo=os.environ.get("DEMO") == "1",
              pibench=os.environ.get("PIBENCH", "/usr/local/bin/pibench"),
              sme=os.environ.get("SME", "/usr/local/bin/sme"))
    host = "127.0.0.1" if dev else "0.0.0.0"
    api = make_server(app, (host, int(os.environ.get("API_PORT", 8080))), dev, Api)
    server = make_server(app, (host, int(os.environ.get("PORT", 8099))), dev)
    app.watch()
    threading.Thread(target=api.serve_forever, daemon=True).start()
    print("Pi 5 Home LLM dashboard on port %d, API on port %d" % (server.server_port, api.server_port),
          flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
