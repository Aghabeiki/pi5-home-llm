"""The dashboard's "Find the fastest": how many cores read and write fastest.

The runs go through the engine's queue like questions and are timed by the
engine itself (read_s and write_s of its "done" line). The user's settings do
not change unless "Use these" is pressed.
"""
import random
import threading
import time

import chat
from engine import Unavailable

CORES = (1, 2, 3, 4)
AUTO = 0
LIMIT = 90.0            # seconds for the timed runs, then the test ends
LOAD_LIMIT = 90.0       # seconds for the first run, which may have to load the model
GUESS = 2               # guesses a pass while writing, the same for every run
WRITE_WORDS = 40
READ_WORDS = 180
WARM_WORDS = 40         # one a pass: more than the engine needs to choose its own number (24 passes)
APART = 0.10            # two runs further apart than this are both shown
BETTER = 0.03           # less than this over Auto is no real gain
TOO_LONG = "Stopped: it took too long."
WRITE_PROMPT = "Write a long story about an old lighthouse and the people who kept it."
WORDS = ("the house garden window river morning light children walk under green trees near "
         "small town where people speak about weather bread water music and every day brings "
         "new work for them while old friends sit together on a bench").split()


def read_text(number, seed):
    """About 180 words, another order in every run, so nothing is reused."""
    words = (WORDS * (READ_WORDS // len(WORDS) + 1))[:READ_WORDS]
    random.Random(seed + number).shuffle(words)
    # the first word differs even between two orders that start alike
    return "%d %s" % (number, " ".join(words))


def order():
    """(kind, cores) of every run: once forwards, once backwards."""
    once = [("read", c) for c in CORES] + [("write", c) for c in CORES + (AUTO,)]
    return once + once[::-1]


def summary(runs):
    """The table from {(kind, cores): [words a second, ...]}: rows, choice, notes."""
    out = {"read": [], "write": [], "use": {}, "notes": []}
    for kind, settings, auto in (("read", CORES, CORES[-1]), ("write", CORES + (AUTO,), AUTO)):
        mean = {c: sum(runs[kind, c]) / len(runs[kind, c]) for c in settings if runs.get((kind, c))}
        if len(mean) < len(settings):
            return None
        best = max(mean, key=mean.get)
        use = best
        # reading has no "Auto" run of its own: Auto reads with all cores
        if mean[best] < mean[auto] * (1 + BETTER):
            use = AUTO
            out["notes"].append("%s: no setting is more than %d %% faster than Auto."
                                % ("Reading" if kind == "read" else "Writing", BETTER * 100))
        out["use"][kind] = use
        for c in settings:
            v = runs[kind, c]
            apart = max(v) - min(v) > APART * min(v)
            out[kind].append({"cores": c, "rate": round(mean[c], 1), "best": c == best,
                              "runs": [round(x, 1) for x in v] if apart else None})
    return out


class CoreTest:
    def __init__(self, engine, report, model=lambda: (chat, {})):
        """report(kind, numbers): one line for the log page.
        model(): the chat module of the model in use, and arguments for submit."""
        self.engine, self.report, self.model = engine, report, model
        self.lock = threading.Lock()
        self.thread = None
        self.job = None
        self.halt = ""          # why the runs have to stop
        self.running, self.progress, self.problem, self.result = False, "", "", None

    def status(self):
        return {"running": self.running, "progress": self.progress, "problem": self.problem,
                "result": self.result}

    def start(self):
        with self.lock:
            if self.running:
                return False
            state = self.engine.status()
            if state["state"] == "busy" or self.engine.waiting:
                raise ValueError("An answer is running. Try again when it is done.")
            if state["state"] not in ("ready", "quiet"):
                raise ValueError("The model is not ready yet.")
            self.running, self.halt, self.problem, self.result = True, "", "", None
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return True

    def stop(self, why="Stopped, because a question came."):
        """Called before a question is handed to the engine: it goes first."""
        with self.lock:
            if not self.running:
                return
            self.halt = self.halt or why
            job = self.job
        if job is not None:
            self.engine.cancel(job)

    def _ask(self, text, most, knobs, deadline):
        """The done line of one run, or None when the test has to end."""
        with self.lock:             # after stop() nothing more is queued
            if self.halt:
                return None
            talk, more = self.model()
            fields = {"text": talk.render([{"role": "user", "content": text}]), "max": most,
                      "temp": 0, "top_k": 1, "top_p": 1.0, "stop": [], "try": knobs}
            job = self.job = self.engine.submit(fields, "test", **more)
        late = lambda: time.monotonic() > deadline
        for kind, value in self.engine.follow(job, late):
            if kind in ("error", "refused") and not self.halt:
                self.halt = "The test failed: %s" % value
            elif kind == "done" and not value.get("stopped"):
                return None if self.halt else value
        self.halt = self.halt or (TOO_LONG if late() else "Stopped.")
        return None

    def _run(self):
        runs, seed = {}, random.randrange(1 << 30)
        try:
            steps = order()
            self.progress = "loading the model"
            # not timed: brings the model into memory and lets Auto make its choice,
            # so that Auto is not measured while it still tries things out
            ok = self._ask(WRITE_PROMPT, WARM_WORDS, {"cap": AUTO, "read_cap": AUTO, "guess": 0},
                           time.monotonic() + LOAD_LIMIT)
            deadline = time.monotonic() + LIMIT
            for number, (kind, cores) in enumerate(steps):
                if not ok:
                    break
                self.progress = "%d of %d" % (number + 1, len(steps))
                if kind == "read":
                    text, most = read_text(number, seed), 1
                    knobs = {"cap": AUTO, "read_cap": cores, "guess": GUESS}
                else:
                    text, most = WRITE_PROMPT, WRITE_WORDS
                    knobs = {"cap": cores, "read_cap": AUTO, "guess": GUESS}
                ok = self._ask(text, most, knobs, deadline)
                if ok:
                    words = ok["prompt_n"] - ok.get("cached_n", 0) if kind == "read" else ok["n"]
                    seconds = ok[kind + "_s"]
                    if words <= 0 or seconds <= 0:
                        self.halt = "The test failed: nothing was measured."
                        return
                    runs.setdefault((kind, cores), []).append(words / seconds)
            # out of time after every setting ran once: that is still a result
            if ok or self.halt == TOO_LONG:
                self.result = summary(runs)
                if self.result:
                    self._log()
        except (Unavailable, KeyError, TypeError) as e:
            self.halt = "The test failed: %s" % e
        finally:
            with self.lock:
                self.problem, self.job, self.running, self.progress = self.halt, None, False, ""

    def _log(self):
        line = {kind: {str(r["cores"]): r["rate"] for r in self.result[kind]} for kind in ("read", "write")}
        line.update({"use_" + k: v for k, v in self.result["use"].items()})
        self.report("cores", line)
