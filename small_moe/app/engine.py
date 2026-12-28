"""Runs an engine program (engines.py) as a child process and talks to it in JSON lines.

One thread owns the process: it writes requests and commands, waits for the
answers, and starts the program again after a crash, with growing pauses. A second
thread, one for each program, reads everything it says.
"""
import json
import queue
import subprocess
import threading
import time

PAUSES = (1, 2, 4, 8, 16, 32, 60)
QUEUE = 4               # requests at a time: the running one and those that wait
SILENCE = 1800          # seconds without any line before the engine is ended
STOPPING = 120          # the same after "stop": then it has only to end its step
WAIT = 15               # seconds of nothing before a reader of an answer is told so
SOON = 5                # a request waits for a start that is at most this far away
STABLE = 300            # after this long, the next crash counts as the first
SETTLE = 3.0            # quiet seconds before the tool list is saved
UNSUITABLE = 78         # the program's exit code on a processor without the instructions it needs


class Unavailable(Exception):
    """The request cannot be taken now."""


class Job:
    """One request. Read it with Engine.follow()."""

    def __init__(self, fields, source="", beginning=None, talk="chat", model=None, named=False, think=""):
        self.think = think                      # for the log: thinking, and who decided
        self.fields, self.source = fields, source
        self.model, self.named = model, named   # named: the request itself asked for this model
        self.beginning = beginning          # system text and tools, if there are tools
        self.talk = talk                    # of the model it was written for
        self.events = queue.Queue()
        self.cancelled, self.cancelled_at = False, 0.0
        self.counted = self.begun = False   # has a place in the queue; its turn has come
        self.start = None                   # numbers that explain a slow start, for the log


class Engine:
    def __init__(self, command, on_done=None, may_start=lambda: True, pauses=PAUSES, silence=SILENCE,
                 keeper=lambda: None, settle=SETTLE, knobs=dict, debug=None, sampler=None,
                 room=lambda model: None, on_experts=lambda experts: None, choose=lambda job: True):
        """command(): the engines.Program to run, or None when there is no model.

        keeper(): the keeper.Keeper of the running model, or None.
        room(model): MB of memory for the experts of this model, or None.
        on_experts(numbers): what the engine says of its experts; None: it has none now.
        choose(job): before a request's turn, so that command() gives its model
        (None: no request); False if that model is gone.
        """
        self.room, self.on_experts, self.choose = room, on_experts, choose
        self.sent_room = None           # the last number the engine was told
        self._keeper, self.settle = keeper, settle
        self.knobs = knobs              # the user's cores, sent with every request as "try"
        self.debug = debug              # debuglog.Debug
        self.sampler = sampler          # sampler(pid): watches the system during one answer
        self.fresh = False              # started, and nothing loaded or read yet
        self.background = None          # the job that reads a tool list to save it
        self.last_job = 0.0
        self.command, self.on_done, self.may_start = command, on_done, may_start
        self.pauses, self.silence = pauses, silence
        self.stop_silence, self.wait_every = STOPPING, WAIT
        self.lines, self.reader = None, None    # what the program says, and who reads it
        self.jobs = queue.Queue()
        self.waiting = 0
        self.lock = threading.Lock()
        self.process = None
        self.current = None             # the job the engine is working on
        self.input = threading.Lock()   # one writer at a time
        self.program = None             # the engines.Program that was started last
        self.busy = self.quiet = False
        self.reading = None             # [done, of] while the running request's text is read
        self.error = ""
        self.fails, self.next_start, self.started = 0, 0.0, 0.0
        self.last_used = time.monotonic()
        self.number = 0
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    @property
    def keeper(self):
        return self._keeper()

    # ---- called from other threads ----

    def start(self):
        self.thread.start()

    def close(self):
        self.stopping.set()
        if self.thread.is_alive():
            self.thread.join(10)
        self._end()

    def submit(self, fields, source="", beginning=None, talk="chat", model=None, named=False, think=""):
        if self.command() is None:
            raise Unavailable("The model is not ready yet.")
        with self.lock:
            if self.waiting >= QUEUE:
                raise Unavailable("Too many requests are waiting.")
            self.waiting += 1
            self.number += 1
            job = Job(dict(fields, id=self.number), source, beginning, talk, model, named, think)
            job.counted = True
            self.last_used = time.monotonic()
        self.jobs.put(job)
        background = self.background
        if background is not None:
            self.cancel(background)     # a real request goes first
        return job

    def follow(self, job, gone=lambda: False):
        """("text", str) ..., then ("done", dict), ("refused", str) for an error line of the
        engine for this request, or ("error", str). While nothing comes, ("wait", None) now and then.

        Ends early, and stops the engine, when gone() says the reader left.
        Closing the generator early stops the engine too.
        """
        finished, look, last = False, 0.0, time.monotonic()
        try:
            while not finished:
                if time.monotonic() >= look:
                    look = time.monotonic() + 0.25
                    if gone():
                        return
                try:
                    kind, value = job.events.get(timeout=min(0.25, self.wait_every))
                except queue.Empty:
                    if time.monotonic() - last < self.wait_every:
                        continue
                    kind, value = "wait", None
                last = time.monotonic()
                finished = kind not in ("text", "wait")
                yield kind, value
        finally:
            if not finished:
                self.cancel(job)

    def cancel(self, job):
        """Nobody waits for this answer any more."""
        with self.input:
            if job.cancelled:
                return
            job.cancelled, job.cancelled_at = True, time.monotonic()
            with self.lock:
                if not job.begun:
                    self._give_place_back(job)
            if self.current is job:
                try:
                    self._write({"cmd": "stop", "id": job.fields["id"]})
                except (OSError, ValueError):
                    pass        # the engine thread sees the crash

    def _give_place_back(self, job):
        """The job no longer counts for the queue. self.lock is held."""
        if job.counted:
            job.counted = False
            self.waiting -= 1

    def drop(self, model, why):
        """The files of `model` go away: end what runs on it. True while the
        engine program still has them."""
        program = self.program
        if self.pid() is None or not program or program.model != model:
            return False
        with self.input:
            job = self.current
        if job is not None and not job.cancelled:
            job.events.put(("error", why))
            self.cancel(job)
        return True

    def send(self, name):
        """A command without answer: "quiet", "wake" or "preload" (a "wake" after a start)."""
        self.jobs.put(name)

    def update_room(self):
        """Tell the engine a new amount for its experts while it works; it acts at
        the next step. Without work the engine thread does it."""
        with self.input:
            if self.current is None:
                return
            try:
                self._write_room()
            except (OSError, ValueError):
                pass        # the engine thread sees the crash

    def _write_room(self):
        """With self.input held. True if something was written."""
        program = self.program          # None: it starts again
        if self.process is None or program is None or self.sent_room is None:
            return False
        mb = self.room(program.model)
        if mb is None or mb == self.sent_room:
            return False
        self._write({"cmd": "room", "mb": mb})
        self.sent_room = mb
        return True

    def _send_room(self):
        """The same, from the engine thread between requests: waits for the reply."""
        try:
            with self.input:
                if not self._write_room():
                    return
            self._answer("room")
        except OSError:
            self._crashed()

    def _heard(self, reply):
        if isinstance(reply.get("experts"), dict):
            self.on_experts(reply["experts"])

    def touch(self):
        """Someone is about to ask: count the idle time from now."""
        self.last_used = time.monotonic()

    def forgive(self):
        """Forget the failed starts, for another model."""
        self.fails, self.next_start, self.error = 0, 0.0, ""

    def restart(self):
        """Start again before the next request, for a changed word list."""
        self.program = None

    def pid(self):
        p = self.process
        return p.pid if p is not None and p.poll() is None else None

    def idle_seconds(self):
        return 0.0 if self.busy or self.waiting else time.monotonic() - self.last_used

    def status(self):
        if self.command() is None:
            state = "no_model"
        elif self.busy:
            state = "busy"
        elif self.process is not None and self.process.poll() is None:
            state = "quiet" if self.quiet else "ready"
        elif self.fails:
            state = "restarting" if self.next_start < float("inf") else "stopped"
        else:
            state = "starting"
        return {"state": state, "error": self.error, "waiting": max(0, self.waiting - self.busy),
                "reading": self.reading}

    # ---- the engine thread ----

    def _loop(self):
        while not self.stopping.is_set():
            try:
                item = self.jobs.get(timeout=0.2)
            except queue.Empty:
                item = None
            if isinstance(item, Job):
                with self.lock:
                    item.begun = True
            try:
                turn = item if isinstance(item, Job) and not item.cancelled else None
                there = self.choose(turn)       # may change what command() says
                self._supervise()
                if turn:
                    self._await_start(turn)
                self._send_room()
                if isinstance(item, Job):
                    self._serve(item, there)
                elif item:
                    self._command(item)
                elif self.keeper:
                    self._keep()
            except Exception as e:      # the thread must live on
                why = self.error = "Engine handling failed: %s" % e
                print(why, flush=True)
                if isinstance(item, Job):
                    item.events.put(("error", why))
            finally:
                if isinstance(item, Job):
                    self.busy = False
                    with self.lock:
                        self._give_place_back(item)
                    self.last_used = self.last_job = time.monotonic()
        self._end()

    def _end(self):
        p = self.process
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        self.reader.join(5)         # nothing it read counts after this
        if not self.reader.is_alive():
            p.stdout.close()
        self.process = None         # only now: until here the program has its files

    def _crashed(self):
        """The engine program has ended, or is of no more use."""
        p = self.process
        if p is None:
            return
        self._end()
        code = p.returncode
        if time.monotonic() - self.started > STABLE:
            self.fails = 0
        self.next_start = time.monotonic() + self.pauses[min(self.fails, len(self.pauses) - 1)]
        self.fails += 1
        self.error = "The engine stopped (code %s). It is started again." % code
        if code == UNSUITABLE:
            self.next_start = float("inf")      # it would end the same way
            self.error = "The engine cannot run on this processor. It needs a Raspberry Pi 5."
        self._event("restart", code=code)
        print(self.error, flush=True)

    def _supervise(self):
        program = self.command()
        if self.process is not None:
            if program != self.program:     # settings or model changed
                self._end()
                self.fails, self.next_start = 0, 0.0
            elif self.process.poll() is not None:
                self._crashed()
        if (self.process is None and program is not None and time.monotonic() >= self.next_start
                and self.may_start()):
            self.started = time.monotonic()
            self.program, self.quiet = program, False
            self.fresh = True
            try:
                self.sent_room = self.room(program.model)
                self.on_experts(None)
                flag = program.room_flag
                extra = [] if self.sent_room is None or not flag else [flag, str(self.sent_room)]
                p = subprocess.Popen(program.args + extra, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                self.lines = queue.Queue()
                self.reader = threading.Thread(target=self._read, args=(p.stdout, self.lines), daemon=True)
                self.reader.start()
                self.process = p
            except OSError as e:
                self.next_start = time.monotonic() + self.pauses[-1]
                self.fails += 1
                self.error = "The engine could not start: %s" % e.strerror

    def _await_start(self, job):
        """A request whose turn comes just after a crash waits for the next start, if that is near."""
        if self.process is not None or not 0 < self.next_start - time.monotonic() <= SOON:
            return
        while time.monotonic() < self.next_start and not job.cancelled:
            if self.stopping.wait(0.05):
                return
        self._supervise()

    def _read(self, out, lines):
        """The reader thread: each thing the program says goes into `lines`, None at its end.
        What it says of its experts, and that it answers again, counts at once."""
        try:
            for line in out:
                try:
                    reply = json.loads(line.decode(errors="replace"))
                except ValueError:
                    continue
                if isinstance(reply, dict):
                    self.error = ""
                    self._heard(reply)
                    lines.put(reply)
        finally:
            lines.put(None)

    def _line(self, job=None):
        """The next thing the engine says. OSError at its end, or when it says nothing for
        too long: then it is ended. After "stop" for `job` it gets much less time."""
        since = time.monotonic()
        while True:
            limit, start = self.silence, since
            if job is not None and job.cancelled:
                limit, start = min(limit, self.stop_silence), max(since, job.cancelled_at)
            left = start + limit - time.monotonic()
            if left <= 0:
                self.process.kill()
                raise OSError("no answer")
            try:        # with a job: look again soon, it may be cancelled meanwhile
                reply = self.lines.get(timeout=left if job is None else min(left, 0.25))
            except queue.Empty:
                continue
            if reply is None:
                raise OSError("end of output")
            return reply

    def _write(self, message):
        p = self.process
        if p is None:
            raise OSError("no engine")
        p.stdin.write((json.dumps(message) + "\n").encode())
        p.stdin.flush()

    def _request(self, fields):
        """Hand a request to the engine, with the user's cores (the request's own "try" wins)."""
        knobs = dict(self.knobs(), **fields.get("try", {}))
        self._write(dict(fields, **{"try": knobs}) if knobs else fields)

    def _event(self, kind, **numbers):
        if self.debug:
            self.debug.line(kind, None, numbers)

    def _watch(self):
        """A sampler for the answer that starts now, if the debug log is on."""
        if self.debug and self.sampler and self.debug.on():
            return self.sampler(self.process.pid)
        return None

    def _watched(self, sampler, number):
        if sampler:
            self.debug.line("system", number, sampler.stop())

    def _command(self, name):
        if name == "preload" and self.process is not None:
            name = "wake"           # sent although the engine was never "quiet"
        elif self.process is None or (name == "quiet") == self.quiet:
            return
        try:
            begun = time.monotonic()
            with self.input:
                self._write({"cmd": name})
            self.quiet = name == "quiet"
            if self.quiet:
                self.on_experts(None)       # given back
            if name == "wake":          # wait for the reply: nothing else runs meanwhile
                self._answer(name)
                self._event("load", ms=round((time.monotonic() - begun) * 1000))
            else:
                self._event("quiet")
        except (OSError, AttributeError):
            self._crashed()

    def _answer(self, name, number=None):
        """The engine's reply to a command."""
        while True:
            reply = self._line()
            if reply.get("cmd") == name and (number is None or reply.get("id") == number):
                return reply

    def _replies(self, job):
        """The engine's lines for this request, until its end. OSError if the engine dies."""
        number = job.fields["id"]
        while True:
            reply = self._line(job)
            if "cmd" in reply:      # the answer to "stop", "wake", ...
                continue
            if reply.get("error") and reply.get("id") in (None, number):     # None: an unreadable line
                yield reply
                return
            if reply.get("id") != number:
                continue
            if "debug" in reply:        # numbers for the debug log, before the done line
                if self.debug:
                    self.debug.line(reply["debug"], number, reply.get("v"))
                continue
            yield reply
            if reply.get("done"):
                return

    def _ask(self, name, **fields):
        """The engine's reply to a command with fields."""
        with self.lock:
            self.number += 1
            number = self.number
        with self.input:
            self._write(dict(fields, id=number, cmd=name))
        return self._answer(name, number)

    def _file(self, name, path):
        """{"cmd": "save" or "load"}, and whether the engine could do it."""
        return self._ask(name, file=path).get("ok") is True

    def _held(self, text):
        """{"same", "common"}: what the engine's two chats hold of this text; None if it cannot tell."""
        reply = self._ask("held", text=text)
        numbers = {k: reply.get(k) for k in ("same", "common")}
        if reply.get("ok") is True and all(type(v) is int and v >= 0 for v in numbers.values()):
            return numbers
        return None

    def _load(self, text):
        """Before a request: load the saved file if it saves reading. Numbers for the log."""
        held = self._held(text)
        found = self.keeper.in_file(text) if self.keeper else None
        path = self.keeper.wanted_load(found, held["same"]) if held and found else None
        ok = False
        if path:
            ok = self._file("load", path)
            self.keeper.loaded(ok)
        held = held or {"same": -1, "common": -1}
        return {"held": held["same"], "common": held["common"], "file": found[0] if found else -1,
                "file_common": found[1] if found else -1, "loaded": ok}

    def _keep(self):
        """With nothing else to do: load a saved tool list, or read one and save it."""
        if self.process is None or self.waiting:
            return
        keeper = self.keeper        # of the model that runs; the same one to the end
        if keeper is None:          # the program ended just now: another model is meant
            return
        try:
            if self.fresh:
                self.fresh = False      # it holds nothing: no need to ask
                path = keeper.wanted_load(keeper.in_file())
                if path:
                    keeper.loaded(self._file("load", path))
                return
            if time.monotonic() - self.last_job < self.settle:
                return
            text = keeper.due()
            if not text:
                return
            with self.lock:
                self.number += 1
                job = Job({"id": self.number, "text": text, "max": 1, "temp": 0, "stop": []}, "keep")
            if keeper.back() == 0:     # the engine can go back to this place only
                job.fields["mark"] = len(text.encode("utf-8", "replace"))
            self._load(text)        # a part of it may be in the file already
            if self.quiet:
                self._command("wake")
            self.background = job
            keeper.reading = True
            with self.input:
                if self.waiting:
                    return
                sampler = self._watch()
                self._request(job.fields)
                self.current = job
            reply = {}
            for reply in self._replies(job):
                pass
            self._watched(sampler, job.fields["id"])
            words = reply.get("prompt_n")
            if reply.get("error"):
                keeper.failed(3600)        # too long for the context, or the like
            elif not reply.get("stopped") and type(words) is int:      # else: a request came, later
                if keeper.memory() == "danger":
                    keeper.failed()
                elif self._file("save", keeper.part):
                    keeper.wrote(text, words)
                else:                           # spare the card: not again soon
                    keeper.failed(1800)
        except (OSError, AttributeError):
            self._crashed()
            keeper.failed()
        finally:
            self.background = None
            keeper.reading = False
            with self.input:
                self.current = None

    def _serve(self, job, there=True):
        if job.cancelled:       # left before its turn
            job.events.put(("error", "Stopped."))
            return
        self.busy = True
        if self.process is None:
            job.events.put(("error", self.error or "The engine is starting. Try again shortly."))
            return
        if not there:
            job.events.put(("error", "The model was changed. Ask again."))
            return
        number = job.fields["id"]
        sampler = None
        try:
            self.fresh = False
            if job.source != "test":        # the core test has no use for the file
                job.start = self._load(job.fields.get("text", ""))
            if self.quiet:
                self._command("wake")
            self._send_room()
            if self.process is None:        # it died while it loaded the model
                job.events.put(("error", self.error))
                return
            with self.input:
                if job.cancelled:
                    job.events.put(("error", "Stopped."))
                    return
                sampler = self._watch()
                self._request(job.fields)
                self.current = job
            for reply in self._replies(job):
                if reply.get("error"):      # about this request: the engine itself is fine
                    job.events.put(("refused", str(reply["error"])))
                    return
                if "read" in reply:         # how far the reading of a long text is
                    self.reading = [reply["read"], reply.get("of")]
                    continue
                self.reading = None
                if not reply.get("done") and reply.get("text"):
                    job.events.put(("text", reply["text"]))
        except (OSError, AttributeError):
            self._crashed()
            job.events.put(("error", "The engine stopped during the answer."))
            return
        finally:
            self.reading = None
            with self.input:
                self.current = None
            self._watched(sampler, number)
        self.fails, self.error = 0, ""
        if self.keeper:
            words, written = reply.get("prompt_n"), reply.get("n")
            if type(words) is int and type(written) is int and (written or not reply.get("stopped")):
                self.keeper.seen(job.beginning, job.talk)     # not if left while reading
        if self.on_done:
            self.on_done(job, reply)
        job.events.put(("done", reply))
