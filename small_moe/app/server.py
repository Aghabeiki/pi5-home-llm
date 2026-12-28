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
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import catalog
import chat
import cost
from engine import Unavailable
from state import App, UnknownModel

INGRESS = "172.30.32.2"
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
KINDS = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
FILES = {"/" + name: (name, KINDS[os.path.splitext(name)[1]]) for name in os.listdir(STATIC)}
FILES["/"] = FILES["/index.html"]
LONGEST = 4 << 20       # bytes of the longest chat, also with \u signs; for the API and the page's chat
DROP = 16 << 20         # bytes of a refused body that are still read, so that the answer arrives
PIECE = 1 << 16
CHUNK = re.compile(rb"([0-9a-fA-F]{1,8})[ \t]*(;.*)?\r?\n")        # the size line of a chunked body
TOO_LONG = "too many words for the context"       # the engine's words


class Thoughts:
    """Splits the model's text, which comes in pieces, into thoughts and the answer."""

    def __init__(self, inside=False, calls=False, talk=chat):
        self.inside, self.calls = inside, calls     # calls: tools are offered
        self.talk = talk            # the chat module of the model: its marks
        self.text = ""              # not sorted yet: it may be the start of a control word
        self.name = False           # the channel's name may come next
        self.thought = ""
        self.answer = ""
        self.thinks = self.gap = self.after = self.answered = False
        self.begun = False          # the answer has a letter

    def feed(self, piece, last=False):
        """(new thought, new answer text). last: nothing more comes."""
        talk = self.talk
        self.text += piece
        self.thought = self.answer = ""
        while True:
            if self.name:
                channel = talk.CHANNEL_NAME
                if channel.startswith(self.text) and self.text != channel and not last:
                    break
                self.text, self.name = self.text.removeprefix(channel), False
            marks = [talk.THOUGHT_END, talk.CHANNEL]
            if self.inside:         # the newline before the end is not part of the thought
                marks.append("\n" + talk.THOUGHT_END)
                if self.calls:      # the model forgot to close the thought
                    marks += [talk.CALL, "\n" + talk.CALL]
            # for some models a thought stands only before the answer: later the marks are text
            over = talk.PROMPT_OPENS_THOUGHT and not self.inside
            if over and self.begun:
                marks = []
            found = [(self.text.find(m), m) for m in marks if m in self.text]
            if found and over and self.text[:min(found)[0]].strip():
                at, mark = min(found)           # the answer begins before this mark
                self._take(self.text[:at + len(mark)])
                self.text = self.text[at + len(mark):]
                continue
            if not found:
                hold = 0
                if not last:
                    hold = max((n for m in marks for n in range(1, len(m)) if self.text.endswith(m[:n])),
                               default=0)
                self._take(self.text[:len(self.text) - hold])
                self.text = self.text[len(self.text) - hold:]
                break
            at, mark = min(found)
            self._take(self.text[:at])
            if mark.endswith(talk.CALL):        # the call stays: it is part of the answer
                self.text = self.text[at:].lstrip("\n")
                self._close()
            else:
                self.text = self.text[at + len(mark):]
                if mark == talk.CHANNEL:
                    self.inside = self.name = True
                elif self.inside:
                    self._close()
        return self.thought, self.answer

    def _close(self):
        self.inside, self.after, self.gap = False, True, self.thinks

    def _take(self, text):
        if self.inside:
            if text:
                self.thought += ("\n" if self.gap else "") + text
                self.thinks, self.gap = True, False
            return
        if self.after and not self.answered:        # no empty lines before the answer
            text = text.lstrip("\n")
        self.answered = self.answered or bool(text)
        self.begun = self.begun or bool(text.strip())
        self.answer += text


class Calls:
    """Takes the thoughts out, and holds back text that may be the start of a tool call."""

    def __init__(self, names, inside=False, talk=chat, tool_list=()):
        self.names = names
        self.talk, self.tool_list = talk, tool_list
        self.text, self.shown = "", 0               # the answer without thoughts
        self.new = ""                               # thoughts not yet fetched
        self.thoughts = Thoughts(inside, bool(names), talk)

    def thought(self):
        """The thoughts that are new since the last call."""
        out, self.new = self.new, ""
        return out

    def feed(self, piece):
        """The new text that is safe to show."""
        thought, text = self.thoughts.feed(piece)
        self.new += thought
        self.text += text
        if not self.names:
            end = len(self.text)
        else:
            mark = self.talk.CALL
            end = self.text.find(mark)
            if end < 0:
                end = len(self.text)
                for n in range(min(len(mark) - 1, end), 0, -1):
                    if self.text.endswith(mark[:n]):
                        end -= n
                        break
        out, self.shown = self.text[self.shown:end], max(self.shown, end)
        return out

    def end(self):
        """(the rest of the plain text, tool calls in OpenAI's shape)."""
        thought, text = self.thoughts.feed("", True)
        self.new += thought
        self.text += text
        rest = self.text[self.shown:]
        if not self.names:
            return rest, []
        # Every call that can be read goes to the program as the model wrote it, also one
        # of a tool it did not offer: the program says so, and the model goes on.
        rest, calls = self.talk.tools.parse_calls(rest, self.tool_list)
        return rest, [{"id": "call_" + secrets.token_hex(12), "type": "function",
                       "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                      for name, args in calls]


def allowed(address, dev):
    return address == ("127.0.0.1" if dev else INGRESS)


def guarded(handle):
    """For what nobody expected: a 500 if nothing was sent yet, and on the log page where it
    happened. The exception's message is left out: it may hold words of the request."""
    def run(self):
        try:
            handle(self)
        except (ConnectionError, socket.timeout):
            pass                # the client left
        except Exception as e:
            print("request failed: %s\n%s" % (type(e).__name__, "".join(traceback.format_tb(e.__traceback__))),
                  flush=True)
            if not self.sent:
                try:
                    self.fail(500, "Something went wrong in the app. Its log says where.")
                except OSError:
                    pass
    return run


class Base(BaseHTTPRequestHandler):
    app = None
    dev = False
    timeout = 30
    server_version = "Pi5HomeLLM"
    sys_version = ""
    sent = False            # the head of the answer is out
    incoming = None         # the request's body while it is read, see body_pieces

    def log_message(self, *args):
        pass

    def head(self, code, kind, length=None):
        self.drop_rest()
        self.sent = True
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

    def chunked(self):
        return "chunked" in (self.headers.get("Transfer-Encoding") or "").lower()

    def body_pieces(self):
        """The body as it arrives. One iterator for each request: what one reader leaves, the next gets."""
        if self.incoming is None:
            self.incoming = self.chunks() if self.chunked() else self.exactly(self.length())
        return self.incoming

    def length(self):
        return int(self.headers.get("Content-Length") or 0)

    def exactly(self, n):
        while n > 0:
            piece = self.rfile.read(min(n, PIECE))
            if not piece:
                raise ValueError("the body ends early")
            n -= len(piece)
            yield piece

    def chunks(self):
        while True:
            line = CHUNK.fullmatch(self.rfile.readline(1024))
            if not line:
                raise ValueError("not chunked as announced")
            size = int(line.group(1), 16)
            if not size:
                break
            yield from self.exactly(size)
            if self.rfile.readline(2) not in (b"\r\n", b"\n"):
                raise ValueError("not chunked as announced")
        for _ in range(100):        # trailers, up to the empty line
            if self.rfile.readline(1024) in (b"\r\n", b"\n", b""):
                return

    def drop_rest(self):
        """Read what is left of a refused body: a close with data unread loses the answer."""
        if self.command != "POST":
            return
        dropped = 0
        try:
            for piece in self.body_pieces():
                dropped += len(piece)
                if dropped > DROP:
                    break
        except (ValueError, OSError):
            pass

    def read_body(self, limit):
        """The JSON object sent, or None after an error answer."""
        try:
            if not self.chunked() and not 0 <= self.length() <= limit:
                self.fail(413, "too large")
                return None
            data = bytearray()
            for piece in self.body_pieces():
                data += piece
                if len(data) > limit:
                    self.fail(413, "too large")
                    return None
            body = json.loads(data or b"{}")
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
    @guarded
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

    @guarded
    def do_POST(self):
        if not allowed(self.client_address[0], self.dev):
            return self.fail(403, "not allowed")
        if self.headers.get("X-Small-Moe") != "1":
            return self.fail(403, "missing header")
        path, app = self.path_only(), self.app
        body = self.read_body(LONGEST if path == "/api/chat" else 64 * 1024)
        if body is None:
            return
        if path == "/api/chat":
            return self.chat(body)
        model = body.get("model")
        actions = {"/api/model/download": lambda: app.start_download(model),
                   "/api/model/stop": lambda: app.stop_download(model),
                   "/api/model/use": lambda: app.use_model(model),
                   "/api/model/remove": lambda: app.remove_model(model),
                   "/api/model/prepare": lambda: app.prepare_again(model),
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
            if self.app.settings.get()["think"][self.app.demo.IN_USE]:
                line({"thought": self.app.demo.THOUGHT})
            line({"text": self.app.demo.ANSWER})
            return line({"done": {}})
        try:
            question = {"messages": body.get("messages")}
            if type(body.get("think")) is bool:         # the switch of this chat; else the model's counts
                question["reasoning"] = {"enabled": body["think"]}
            asked = self.app.ask(question, "chat")
        except ValueError as e:
            return self.fail(400, str(e))
        except Unavailable as e:
            return self.fail(503, str(e))
        self.head(200, "application/x-ndjson")
        events = self.app.engine.follow(asked.job, self.gone)
        calls = Calls(set(), inside=asked.inside, talk=asked.talk)

        def write(text):
            thought = calls.thought()
            if thought:
                line({"thought": thought})
            if text:
                line({"text": text})

        try:
            for kind, value in events:
                if kind == "text":
                    write(calls.feed(value))
                elif kind == "wait":
                    line({})            # nothing to show: keeps a quiet connection open
                else:
                    if kind == "done":
                        write(calls.end()[0])
                        value = dict(value, cut=asked.full(value), model=asked.job.model)
                    line({"error" if kind == "refused" else kind: value})
        except OSError:
            pass        # the page was closed
        finally:
            events.close()      # stops the engine if the answer is not finished


class Api(Base):
    """OpenAI-style API, no key. A JSON content type is required: a web page of another site cannot send one
    without asking first, and that is refused. This is no wall: a page whose own name is made to point here
    (DNS rebinding) counts as the same site. Whoever can reach the port can use the model."""

    def fail(self, code, message, name=None):
        kind = "invalid_request_error" if code < 500 else "server_error"
        self.reply(code, {"error": {"message": message, "type": kind, "code": name or code}})

    def api_path(self):
        """The path without "/v1": some programs leave it out of the address."""
        path = self.path_only()
        return path[3:] if path.startswith("/v1/") else path

    def about(self, model):
        """A model, its limits and whether it is the one in use. There is no standard for the limits, so the
        names used by OpenRouter (context_length, pricing, ...) and vLLM (max_model_len)."""
        context = self.app.context_of(model)
        answer = context // 4           # longer ones are allowed; this leaves room for the question
        status = {"value": "loaded" if model == self.app.in_use() else "unloaded"}
        out = {"id": model, "object": "model", "created": self.app.model_time(model), "owned_by": "local",
                "status": status,       # the words of llama.cpp's server
                "name": catalog.MODELS[model]["name"],
                "context_length": context, "max_model_len": context, "max_completion_tokens": answer,
                "top_provider": {"context_length": context, "max_completion_tokens": answer},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["max_tokens", "temperature", "top_p", "top_k", "stop",
                                         "tools", "tool_choice", "response_format",
                                         "reasoning", "reasoning_effort", "include_reasoning"]}
        # how OpenRouter says it; the model can only think or not, so there is one word for "on"
        out["reasoning"] = {"mandatory": False, "default_enabled": self.app.settings.get()["think"][model],
                            "supported_efforts": ["medium", "none"], "default_effort": "medium"}
        prices = self.app.word_prices(model)        # of one word; None without a price or speed
        if prices:
            out["pricing"] = {"prompt": prices[0], "completion": prices[1], "input_cache_read": "0"}
        return out

    @guarded
    def do_GET(self):
        if self.api_path() == "/models":
            return self.reply(200, {"object": "list",
                                    "data": [self.about(n) for n in self.app.ready_models()]})
        for name in self.app.ready_models():
            if self.api_path() == "/models/" + name:
                return self.reply(200, self.about(name))
        self.fail(404, "not found")

    @guarded
    def do_POST(self):
        if self.api_path() != "/chat/completions":
            return self.fail(404, "not found")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            return self.fail(415, "Content-Type must be application/json.")
        body = self.read_body(LONGEST)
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
        except UnknownModel as e:
            return self.reply(404, {"error": {"message": str(e), "type": "invalid_request_error",
                                              "param": "model", "code": "model_not_found"}})
        except ValueError as e:
            return self.fail(400, str(e))
        except Unavailable as e:
            return self.fail(503, str(e))
        events = self.app.engine.follow(asked.job, self.gone)
        try:
            self.answer(body, asked, events)
        except OSError:
            pass                # the client left
        finally:
            events.close()      # stops the engine if the answer is not finished

    def answer(self, body, asked, events):
        calls = Calls(asked.names, asked.inside, asked.talk, asked.tool_list)
        confirm, now = asked.confirm, int(time.time())
        base = {"id": "chatcmpl-%d-%d" % (now, asked.job.fields["id"]), "created": now, "model": asked.job.model}

        def usage(done):
            n, prompt = done.get("n", 0), done.get("prompt_n", 0)
            out = {"prompt_tokens": prompt, "completion_tokens": n, "total_tokens": prompt + n,
                   "prompt_tokens_details": {"cached_tokens": min(prompt, done.get("cached_n", 0))}}
            if done.get("think_n"):
                out["completion_tokens_details"] = {"reasoning_tokens": done["think_n"]}
            price = self.app.answer_cost(cost.seconds_of(done))
            if price is not None:
                out["cost"] = price
            return out

        def reason(done, called):
            return "tool_calls" if called else "length" if asked.full(done) else "stop"

        show = body.get("include_reasoning") is not False

        def why_refused(text):      # programs shorten a chat on this code
            return "context_length_exceeded" if TOO_LONG in text else 400

        if not body.get("stream"):
            text, thoughts = [], []
            for kind, value in events:
                if kind == "text":
                    text.append(calls.feed(value))
                    thoughts.append(calls.thought())
                elif kind == "wait":
                    continue
                elif kind == "error":
                    return self.fail(500, value)
                elif kind == "refused":         # the engine does not take this request
                    return self.fail(400, value, why_refused(value))
                else:
                    rest, made = calls.end()
                    content = "".join(text) + rest
                    if not made and not content.strip() and reason(value, made) == "stop":
                        content = confirm or content
                    message = {"role": "assistant", "content": content}
                    thought = "".join(thoughts) + calls.thought()
                    if thought and show:
                        message["reasoning_content"] = thought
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

        def think():
            thought = calls.thought()
            if thought and show:
                chunk({"reasoning_content": thought})

        self.head(200, "text/event-stream")
        chunk({"role": "assistant", "content": ""})
        for kind, value in events:
            if kind == "text":
                shown = calls.feed(value)
                think()
                if shown:
                    chunk({"content": shown})
            elif kind == "wait":
                self.send_line(": wait\n\n")    # a comment: some clients give up on a silent stream
            elif kind == "error":
                event({"error": {"message": value, "type": "server_error"}})
            elif kind == "refused":
                event({"error": {"message": value, "type": "invalid_request_error", "code": why_refused(value)}})
            else:
                rest, made = calls.end()
                think()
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
