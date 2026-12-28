"""The page of the app in a real browser: every control, used like a person uses it.

The page talks to the real app code with the stand-in engine of the app tests. The
browser is a headless Chrome, driven by its DevTools protocol over a pipe, so that
nothing besides Python is needed. Set CHROME to its program file; without it these
tests are skipped.
"""
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

import test_app as T  # noqa: E402  (not "from": its tests must not run again here)
import demo  # noqa: E402

CHROME = os.environ.get("CHROME")
WAIT = 8                        # seconds until a condition has to be true
PAGES = ("chat", "models", "activity", "settings")
D, MOBILE, E4B, LING = T.D, T.MOBILE, T.E4B, T.LING
GOOGLE = "gemma-4-e2b-google"
GOOGLE_STORED = T.catalog.MODELS[GOOGLE]["stored"]
NAME, MOBILE_NAME, E4B_NAME = ("Gemma 4 E2B", "Gemma 4 E2B Mobile", "Gemma 4 E4B")
KEYS = {"Enter": 13, "Escape": 27, "Tab": 9, "Backspace": 8, "ArrowDown": 40, "ArrowUp": 38, " ": 32}


class Browser:
    """One headless Chrome, spoken to over two pipes."""

    def __init__(self, program):
        self.profile = tempfile.mkdtemp(prefix="chrome-")
        down_read, self.down = os.pipe()
        self.up, up_write = os.pipe()

        def pipes():        # Chrome reads the file 3 and writes the file 4
            a, b = os.dup(down_read), os.dup(up_write)
            os.dup2(a, 100)
            os.dup2(b, 101)
            os.dup2(100, 3)
            os.dup2(101, 4)

        self.process = subprocess.Popen(
            [program, "--no-sandbox", "--disable-gpu", "--remote-debugging-pipe", "--no-first-run",
             "--disable-background-networking", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
             "--user-data-dir=" + self.profile], preexec_fn=pipes, close_fds=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(down_read)
        os.close(up_write)
        self.read, self.number, self.listeners = b"", 0, {}

    def call(self, method, params=None, session=None):
        self.number += 1
        number = self.number
        message = {"id": number, "method": method, "params": params or {}}
        if session:
            message["sessionId"] = session
        data = json.dumps(message).encode() + b"\0"
        while data:
            data = data[os.write(self.down, data):]
        end = time.monotonic() + 30
        while True:
            while b"\0" not in self.read:
                if not select.select([self.up], [], [], max(0, end - time.monotonic()))[0]:
                    raise TimeoutError("the browser does not answer: " + method)
                part = os.read(self.up, 1 << 16)
                if not part:
                    raise RuntimeError("the browser is gone")
                self.read += part
            line, self.read = self.read.split(b"\0", 1)
            got = json.loads(line)
            if "method" in got and got.get("sessionId") in self.listeners:
                self.listeners[got["sessionId"]](got["method"], got["params"])
            if got.get("id") == number:
                if "error" in got:
                    raise RuntimeError("%s: %s" % (method, got["error"]))
                return got["result"]

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        os.close(self.down)
        os.close(self.up)
        shutil.rmtree(self.profile, ignore_errors=True)


# The element of a selector that is shown (and has this text).
FIND = """((sel, text) => [...document.querySelectorAll(sel)].find(e => e.checkVisibility({checkVisibilityCSS: true})
  && (text === null || e.textContent.trim() === text)))"""


class Tab:
    """One page in its own storage. It notes what goes wrong in it."""

    def __init__(self, browser, idle=lambda: None):
        self.browser, self.idle = browser, idle
        self.context = browser.call("Target.createBrowserContext")["browserContextId"]
        target = browser.call("Target.createTarget", {"url": "about:blank",
                                                      "browserContextId": self.context})["targetId"]
        self.session = browser.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        self.problems, self.urls = [], {}
        browser.listeners[self.session] = self.event
        for domain in ("Runtime", "Log", "Network", "Page", "DOM", "Accessibility"):
            self.call(domain + ".enable")
        self.size(1000, 800)

    def event(self, method, p):
        if method == "Runtime.exceptionThrown":
            d = p["exceptionDetails"]
            self.problems.append("exception: " + d.get("exception", {}).get("description", d.get("text", "")))
        elif method == "Runtime.consoleAPICalled" and p["type"] in ("error", "assert"):
            self.problems.append("console: " + " ".join(str(a.get("value", a.get("description"))) for a in p["args"]))
        elif method == "Log.entryAdded" and p["entry"]["level"] == "error" and p["entry"]["source"] != "network":
            self.problems.append("console: " + p["entry"]["text"])
        elif method == "Network.requestWillBeSent":
            self.urls[p["requestId"]] = p["request"]["url"]
        elif method == "Network.responseReceived" and p["response"]["status"] >= 400:
            self.problems.append("request: %d %s" % (p["response"]["status"], p["response"]["url"]))
        elif method == "Network.loadingFailed" and not p.get("canceled"):
            self.problems.append("request: %s %s" % (p["errorText"], self.urls.get(p["requestId"], "?")))

    def call(self, method, params=None):
        return self.browser.call(method, params, self.session)

    def close(self):
        self.browser.listeners.pop(self.session, None)
        self.browser.call("Target.disposeBrowserContext", {"browserContextId": self.context})

    def js(self, expression):
        got = self.call("Runtime.evaluate", {"expression": expression, "returnByValue": True,
                                             "awaitPromise": True, "userGesture": True})
        if "exceptionDetails" in got:
            raise RuntimeError(got["exceptionDetails"].get("exception", {}).get("description"))
        return got["result"].get("value")

    def poke(self):
        """The page asks the app now instead of in 3 seconds, as after coming back to its tab."""
        self.js("document.dispatchEvent(new Event('visibilitychange'))")

    def until(self, what, wait=WAIT, say=None):
        """Waits for a JavaScript expression or a function to be true, and returns it."""
        end, poked = time.monotonic() + wait, time.monotonic()
        while True:
            got = what() if callable(what) else self.js(what)
            if got:
                return got
            if time.monotonic() > end:
                raise AssertionError("waited in vain for: %s" % (say or what))
            self.idle()
            if time.monotonic() - poked > 0.25:
                poked = time.monotonic()
                self.poke()
            time.sleep(0.02)

    def size(self, width, height):
        self.call("Emulation.setDeviceMetricsOverride",
                  {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})

    def scheme(self, name):
        self.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-color-scheme", "value": name}]})

    def open(self, url):
        self.call("Page.navigate", {"url": url})
        self.until("document.readyState === 'complete' && location.href !== 'about:blank'")

    def reload(self):
        self.js("window.old = 1")
        self.call("Page.reload")
        self.until("!window.old && document.readyState === 'complete'")
        self.loaded()

    def loaded(self):
        self.until("!!document.body.dataset.page && !document.querySelector('#state span').textContent.startsWith('Conn')")

    # ---- what a person sees ----

    def shown(self, sel, text=None):
        return self.js("!!%s(%s, %s)" % (FIND, json.dumps(sel), json.dumps(text)))

    def text(self, sel):
        """The text of an element as it is shown; "" if it is not."""
        return self.js("(%s(%s, null) || {innerText: ''}).innerText" % (FIND, json.dumps(sel)))

    def says(self, sel, part, wait=WAIT):
        self.until("(%s(%s, null) || {innerText: ''}).innerText.includes(%s)"
                   % (FIND, json.dumps(sel), json.dumps(part)), wait, "%s to say %r" % (sel, part))

    def prop(self, sel, name):
        return self.js("document.querySelector(%s)[%s]" % (json.dumps(sel), json.dumps(name)))

    # ---- mouse and keys ----

    def place(self, sel, text=None):
        """The middle of a control that can be used: shown, not disabled, nothing over it."""
        look = """(() => {
          const e = %s(%s, %s);
          if (!e) return "not shown";
          if (e.matches(":disabled")) return "disabled";
          e.scrollIntoView({block: "nearest", inline: "nearest"});
          let r = e.getClientRects()[0], x = r.x + r.width / 2, y = r.y + r.height / 2;
          let hit = document.elementFromPoint(x, y);
          if (hit !== e && !e.contains(hit)) {
            e.scrollIntoView({block: "center"});
            r = e.getClientRects()[0]; x = r.x + r.width / 2; y = r.y + r.height / 2;
            hit = document.elementFromPoint(x, y);
          }
          if (hit !== e && !e.contains(hit)) return "covered by " + (hit ? hit.outerHTML.slice(0, 80) : "nothing");
          return [x, y];
        })()""" % (FIND, json.dumps(sel), json.dumps(text))
        end = time.monotonic() + WAIT
        while True:
            got = self.js(look)
            if isinstance(got, list):
                return got
            if time.monotonic() > end:
                raise AssertionError("cannot use %s %s: %s" % (sel, text or "", got))
            self.idle()
            self.poke()
            time.sleep(0.05)

    def choose(self, sel, key="ArrowDown"):
        """The choice above or below in a list. A click would open the browser's own menu, which
        cannot be reached from here: the list only gets the focus, then a real key."""
        self.place(sel)
        self.js("document.querySelector(%s).focus()" % json.dumps(sel))
        self.key(key)

    def mouse(self, kind, x, y, **more):
        self.call("Input.dispatchMouseEvent", dict(type=kind, x=x, y=y, **more))

    def click(self, sel, text=None):
        x, y = self.place(sel, text)
        self.mouse("mouseMoved", x, y)
        for kind in ("mousePressed", "mouseReleased"):
            self.mouse(kind, x, y, button="left", clickCount=1)

    def key(self, key, shift=False):
        more = {"key": key, "windowsVirtualKeyCode": KEYS[key], "modifiers": 8 if shift else 0}
        text = {"Enter": "\r", " ": " "}.get(key)
        down = dict(more, type="keyDown", text=text) if text else dict(more, type="rawKeyDown")
        self.call("Input.dispatchKeyEvent", down)
        self.call("Input.dispatchKeyEvent", dict(more, type="keyUp"))

    def type(self, text):
        self.call("Input.insertText", {"text": text})

    def fill(self, sel, text):
        """Click into a field, select all of it, write something else."""
        self.click(sel)
        self.call("Input.dispatchKeyEvent", {"type": "rawKeyDown", "key": "a", "modifiers": 2,
                                             "windowsVirtualKeyCode": 65, "commands": ["selectAll"]})
        if text:
            self.type(text)
        else:
            self.key("Backspace")

    def focused(self):
        return self.js("document.activeElement.id || document.activeElement.textContent.trim().slice(0, 40)")


browser = None


def setUpModule():
    global browser
    if CHROME:
        browser = Browser(CHROME)


def tearDownModule():
    if browser:
        browser.close()


@unittest.skipUnless(CHROME, "set CHROME to a headless Chrome to test the page")
class PageTest(unittest.TestCase):
    """The app of the app tests: the default model is on the card, two more are on a server."""
    ling = False        # with a model with experts on a server too
    google = False      # with the model on Google's engine, and its stand-in

    def setUp(self):
        m = self.m = T.ModelsTest("test_download_does_not_switch")
        if self.ling:
            usual = m.more_files
            m.more_files = lambda: dict(usual(), **{LING: (("x/y", T.LING_GGUF, 400),)})
        if self.google:
            files, more = m.more_files, m.more
            m.more_files = lambda: dict(files(), **{GOOGLE: (("k/l", GOOGLE_STORED, 400),)})
            m.more = lambda: dict(more(), google=(T.FAKE, "google"))
        m.setUp()
        self.addCleanup(m.doCleanups)
        self.addCleanup(m.tearDown)
        self.app = m.app
        self.url = "http://127.0.0.1:%d/" % m.port
        self.expected = []          # parts of problems that the test brings about itself
        self.tabs = []
        self.tab = self.new_tab()

    def new_tab(self):
        tab = Tab(browser, self.app.tick)
        self.tabs.append(tab)
        return tab

    def tearDown(self):
        problems = []
        for tab in self.tabs:
            tab.js("1")             # reads the events that wait
            problems += [p for p in tab.problems if not any(x in p for x in self.expected)]
            tab.close()
        self.assertEqual(problems, [])

    # ---- steps used by several tests ----

    def show(self, page="chat"):
        self.tab.open(self.url + "#/" + page)
        self.tab.loaded()

    def go(self, page):
        self.tab.click(".top nav a[href='#/%s']" % page)
        self.tab.until("document.body.dataset.page === %s" % json.dumps(page))

    def get(self, name):
        """Download a model and wait until it is prepared, without the page."""
        self.assertEqual(self.m.post("/api/model/download", {"model": name})[0], 200)
        self.wait(lambda: self.app.ready(name))

    def wait(self, what):
        self.tab.until(what, say="the app")

    def ask(self, text, done=True):
        tab = self.tab
        count = tab.js("document.querySelectorAll('.said').length")
        tab.fill("#question", text)
        tab.until("!document.querySelector('#chat-send').disabled")
        tab.key("Enter")
        tab.until("document.querySelectorAll('.said').length === %d" % (count + 1))
        if done:
            self.answered()

    def answered(self):
        self.tab.until("document.querySelector('#chat-stop').hidden", say="the end of the answer")

    def last(self, part=""):
        return self.tab.text(".said:last-of-type " + part)

    def requests_to_engine(self):
        """The questions the engine got, the newest last."""
        return [x for x in self.m.told_to(self.app.active()) if "text" in x and "cmd" not in x]

    def row(self, name):
        """A selector for a model's row on the page "Models"."""
        number = list(T.catalog.MODELS).index(name) + 1
        return "#model-list .model:nth-child(%d)" % number

    def press(self, name, button):
        self.tab.click(self.row(name) + " button", button)

    # ---- 1: the four pages ----

    def test_1_pages(self):
        tab = self.tab
        tab.open(self.url)
        tab.loaded()
        self.assertEqual(tab.js("document.body.dataset.page"), "chat")
        for page in ("models", "activity", "settings", "chat", "activity"):
            self.go(page)
            self.assertEqual(tab.js("location.hash"), "#/" + page)
            self.assertEqual(tab.js("[...document.querySelectorAll('.page')].filter(e => !e.hidden).map(e => e.id)"),
                             [page])
            self.assertEqual(tab.js("[...document.querySelectorAll('[aria-current]')].map(e => e.hash)"),
                             ["#/" + page])
        tab.reload()
        self.assertEqual(tab.js("document.body.dataset.page"), "activity")
        tab.js("location.hash = '#/nothing'")
        tab.until("document.body.dataset.page === 'activity' && !document.querySelector('#activity').hidden")
        tab.open(self.url)                  # no address: the last page
        tab.loaded()
        self.assertEqual(tab.js("document.body.dataset.page"), "activity")

    # ---- 2: the chat ----

    def test_2_chat_typing_and_answer(self):
        tab = self.tab
        self.show()
        send = lambda: tab.prop("#chat-send", "disabled")
        self.assertTrue(send())
        tab.click("#question")
        tab.type("   ")
        self.assertTrue(send(), "only blanks")
        tab.fill("#question", "first")
        self.assertFalse(send())
        tab.key("Enter", shift=True)
        tab.type("line")
        self.assertEqual(tab.prop("#question", "value"), "first\nline")
        self.assertEqual(tab.js("document.querySelectorAll('.said').length"), 0)
        tab.key("Enter")
        self.answered()
        self.assertEqual(tab.prop("#question", "value"), "")
        self.assertEqual(tab.text(".asked"), "first\nline")
        self.assertEqual(self.last(".text"), "Hello there سلام")
        self.assertIn(NAME, self.last(".foot .hint"))
        self.assertIn("wrote 3", self.last(".foot .hint"))
        self.assertEqual(tab.text("#chat-now") or tab.prop("#chat-now", "textContent"), "Answer ready")
        tab.fill("#question", "second")
        tab.click("#chat-send")
        self.answered()
        text = self.requests_to_engine()[-1]["text"]
        for part in ("first\nline", "Hello there", "second"):
            self.assertIn(part, text)

    def test_2_chat_stop(self):
        tab = self.tab
        self.show()
        self.ask("LONG", done=False)
        tab.until("document.querySelector('.said .text').textContent.includes('la la')")
        self.assertFalse(tab.shown("#chat-send"))
        tab.click("#chat-stop")
        self.answered()
        self.assertIn("la la", self.last(".text"))
        self.assertIn("Stopped.", self.last(".foot .hint"))
        self.assertFalse(tab.shown(".said .alert"))
        self.assertTrue(tab.shown("#chat-send"))
        kept = self.last(".text")
        tab.reload()
        self.assertEqual(self.last(".text"), kept)
        self.wait(lambda: not self.app.engine.busy)

    def test_2_chat_failed_try_again(self):
        tab = self.tab
        self.show()
        self.ask("good one")
        self.ask("FAIL")
        self.assertIn("too long", self.last(".alert"))
        self.assertEqual(tab.text("#chat-now") or tab.prop("#chat-now", "textContent"), "That did not work")
        self.ask("next")
        self.assertNotIn("FAIL", self.requests_to_engine()[-1]["text"], "a failed question is sent again")
        before = len(self.requests_to_engine())
        tab.click(".said .foot button", "Try again")
        self.wait(lambda: len(self.requests_to_engine()) > before)
        self.answered()
        self.assertEqual(tab.js("[...document.querySelectorAll('.asked')].map(e => e.textContent)"),
                         ["good one", "next", "FAIL"])

    def test_2_chat_thoughts_copy_reload(self):
        tab = self.tab
        browser.call("Browser.grantPermissions", {"origin": self.url.rstrip("/"), "browserContextId": tab.context,
                                                  "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]})
        self.show()
        self.ask("THINK")
        self.assertFalse(tab.prop(".thoughts", "open"), "thoughts are folded")
        self.assertNotIn("Let me see", self.last())
        tab.click(".thoughts summary")
        self.assertIn("Let me see.", self.last(".thoughts p"))
        tab.click(".said .foot button", "Copy")
        tab.says("#toast", "Copied.")
        self.assertEqual(tab.js("navigator.clipboard.readText()"), "Hello there سلام")
        # without the clipboard of the browser, as under plain http in a home network
        tab.js("navigator.clipboard.writeText('old')")
        tab.js("window.real = navigator.clipboard;"
               "Object.defineProperty(navigator, 'clipboard', {value: undefined, configurable: true})")
        tab.click(".said .foot button", "Copy")
        tab.until("window.real.readText().then(t => t === 'Hello there سلام')", say="the copy without clipboard")
        self.go("models")
        self.go("chat")
        tab.reload()
        self.assertIn("Hello there", self.last(".text"))
        self.assertEqual(tab.text(".asked"), "THINK")

    def test_2_chat_reload_while_answering(self):
        tab = self.tab
        self.show()
        self.ask("LONG question", done=False)
        tab.until("document.querySelector('.said .text').textContent.includes('la')")
        tab.reload()
        self.wait(lambda: not self.app.engine.busy)
        self.assertEqual(tab.text(".asked"), "LONG question", "a reload during the answer loses the question")
        self.assertNotIn("No connection", tab.text("#talk"), "a reload is told as a lost connection")

    def test_2_chat_new(self):
        tab = self.tab
        self.show()
        self.assertFalse(tab.shown("#chat-new"))
        self.ask("one")
        tab.click("#chat-new")
        self.assertEqual(tab.js("document.querySelectorAll('.said, .asked').length"), 0)
        self.assertTrue(tab.shown("#welcome"))
        self.assertEqual(tab.focused(), "question")
        self.ask("LONG", done=False)
        tab.until("document.querySelector('.said .text').textContent.includes('la')")
        tab.click("#chat-new")
        self.wait(lambda: not self.app.engine.busy)
        self.assertEqual(tab.js("document.querySelectorAll('.said, .asked').length"), 0)
        self.assertTrue(tab.shown("#welcome"))
        self.assertIsNone(tab.js("sessionStorage.getItem('pi5-home-llm-chat')"))
        status = tab.prop("#chat-now", "textContent")
        self.ask("two")
        text = self.requests_to_engine()[-1]["text"]
        self.assertNotIn("one", text)
        self.assertNotIn("LONG", text)
        self.assertNotIn("la la", self.last())
        self.assertNotEqual(status, "Reading", "a screen reader is still told \"Reading\" after New chat")

    def test_2_chat_think_switch(self):
        tab = self.tab
        self.show()
        on = lambda: tab.prop("#chat-think", "checked")
        self.assertTrue(on())
        self.ask("by the setting")
        self.assertEqual(self.app.log[-1]["think"], "on, setting")
        self.app.settings.set({"think": {self.app.in_use(): False}})
        tab.until("!document.querySelector('#chat-think').checked")
        self.ask("by the setting, off")
        self.assertEqual(self.app.log[-1]["think"], "off, setting")
        tab.click(".pill")
        self.assertTrue(on())
        tab.poke()
        self.ask("asked")
        self.assertEqual(self.app.log[-1]["think"], "on, asked")
        self.assertTrue(on())
        tab.click("#chat-new")
        tab.until("!document.querySelector('#chat-think').checked")

    def test_2_chat_suggestion(self):
        tab = self.tab
        self.show()
        text = tab.text("#welcome-try button")
        tab.click("#welcome-try button")
        self.answered()
        self.assertEqual(tab.text(".asked"), text)

    # ---- 3: answers as text ----

    def render(self, text):
        """The HTML that render() of text.js makes, and the milliseconds it took."""
        return self.tab.js("""import(new URL('text.js', location)).then(({render}) => {
            window.box = document.createElement('div');
            document.body.append(box);
            const start = performance.now();
            render(box, %s);
            const ms = performance.now() - start, html = box.innerHTML;
            box.remove();
            return [html, ms];
        })""" % json.dumps(text))

    def html(self, text):
        return self.render(text)[0].replace(' dir="auto"', "")

    def test_3_blocks(self):
        self.show()
        html = self.html
        self.assertEqual(html("# One\n### Three **bold**"), "<h4>One</h4><h4>Three <strong>bold</strong></h4>")
        self.assertEqual(html("- a\n  - b\n    - c\n- d"),
                         "<ul><li>a<ul><li>b<ul><li>c</li></ul></li></ul></li><li>d</li></ul>")
        self.assertEqual(html("3. a\n4. b"), '<ol start="3"><li>a</li><li>b</li></ol>')
        self.assertEqual(html("| a | b |\n|---|:-:|\n| 1 | *2* |"),
                         '<div class="scroll"><table><tr><th>a</th><th>b</th></tr>'
                         "<tr><td>1</td><td><em>2</em></td></tr></table></div>")
        self.assertEqual(html("```py\n**x** <b>\n  y\n```"), "<pre><code>**x** &lt;b&gt;\n  y</code></pre>")
        self.assertEqual(html("```\nnot closed\n# no heading"), "<pre><code>not closed\n# no heading</code></pre>")
        self.assertEqual(html("a\nb\n\n> c\n\n---"), "<p>a<br>b</p><blockquote>c</blockquote><hr>")
        self.assertEqual(html("سلام **دنیا**، `کد`"), "<p>سلام <strong>دنیا</strong>، <code>کد</code></p>")
        self.assertIn('dir="auto"', self.render("سلام")[0])
        self.assertEqual(html(""), "")
        self.assertEqual(html("\n \n"), "")

    def test_3_nothing_becomes_part_of_the_page(self):
        self.show()
        for text in ("<img src=x onerror=window.bad=1>", "<script>window.bad=1</script>",
                     "- <script>x</script>\n\n| <img src=x> |\n|---|\n| <b> |", "# <iframe src=x>"):
            html = self.html(text)
            for tag in ("<img", "<script", "<iframe", "<b>"):
                self.assertNotIn(tag, html)
        for address in ("javascript:alert(1)", "JAVASCRIPT:alert(1)", "data:text/html,x", "vbscript:x"):
            self.assertNotIn("<a ", self.html("[click](%s)" % address))
        self.assertEqual(self.html("[a](https://example.org/x)"),
                         '<p><a href="https://example.org/x" target="_blank" rel="noopener noreferrer">a</a></p>')
        self.assertIsNone(self.tab.js("window.bad"))

    def test_3_long_texts_are_quick(self):
        self.show()
        slow = {}
        for name, text in (("*", "*" * 20000), ("[", "[" * 20000), ("`", "`" * 20000), ("*a", "*a " * 7000),
                           ("[a](", "[a](" * 5000), ("**", "** " * 7000)):
            ms = self.render(text)[1]
            if ms >= 1000:
                slow[name] = round(ms)
        self.assertEqual(slow, {})

    def test_3_table_right_after_a_line(self):
        self.show()
        self.assertIn("<table>", self.html("The numbers:\n| a | b |\n|---|---|\n| 1 | 2 |"))

    def test_3_code_in_a_list(self):
        self.show()
        self.assertIn("<pre>", self.html("1. Run this:\n\n   ```\n   ls -l\n   ```\n2. Done"))

    def test_3_code_right_under_a_list_line(self):
        self.show()
        self.assertIn("<pre>", self.html("1. Run this:\n   ```\n   ls -l\n   ```\n2. Done"))

    def test_3_link_with_brackets(self):
        self.show()
        self.assertIn('href="https://example.org/a_(b)"', self.html("[x](https://example.org/a_(b))"))

    # ---- 4: the models ----

    def slow_downloads(self):
        """The download server sends the first part of a file and waits for release.set()."""
        release = threading.Event()

        class Held:
            def __init__(self, out):
                self.out = out

            def write(self, data):
                if len(data) < 4096:        # the headers
                    return self.out.write(data)
                half = len(data) // 2
                self.out.write(data[:half])
                self.out.flush()
                release.wait(20)
                self.out.write(data[half:])

            def __getattr__(self, name):
                return getattr(self.out, name)

        class Slow(T.Fake):
            def do_GET(self):
                if not self.path.startswith("/api/"):
                    self.wfile = Held(self.wfile)
                try:
                    super().do_GET()
                except OSError:
                    pass

        self.m.web.RequestHandlerClass = Slow
        self.addCleanup(release.set)
        return release

    def test_4_never_downloaded(self):
        """The Mobile model shares its helper file with the one on the card."""
        self.show("models")
        self.tab.click("#models-all")
        row = self.tab.text(self.row(MOBILE))
        self.assertNotIn("Stopped at", row, "a model never downloaded is shown as a stopped download")
        self.assertTrue(self.tab.shown(self.row(MOBILE) + " button", "Download"))

    def test_4_fold(self):
        tab = self.tab
        self.show("models")
        rows = lambda: tab.js("[...document.querySelectorAll('.model')].filter(e => e.checkVisibility()).length")
        self.assertEqual(rows(), 0)
        self.assertEqual(tab.text("#models-all"), "Show all (%d)" % (len(T.catalog.MODELS) - 1))
        tab.click("#models-all")
        self.assertEqual(rows(), len(T.catalog.MODELS) - 1)
        self.assertEqual(tab.js("document.querySelector('#models-all').ariaExpanded"), "true")
        tab.reload()
        self.assertEqual(rows(), len(T.catalog.MODELS) - 1)
        tab.click("#models-all", "Show less")
        tab.reload()
        self.assertEqual(rows(), 0)

    def test_4_download_stop_go_on_use(self):
        tab = self.tab
        release = self.slow_downloads()
        self.show("models")
        tab.click("#models-all")
        self.press(E4B, "Download")
        tab.until(lambda: tab.shown(self.row(E4B) + " button", "Stop"))
        tab.says(self.row(E4B), "% of")
        self.assertTrue(tab.shown(self.row(E4B) + " .meter"))
        other = json.dumps(self.row(MOBILE) + " button")
        self.assertTrue(tab.js("[...document.querySelectorAll(%s)].find(b => !b.hidden && "
                               "['Download', 'Go on'].includes(b.textContent)).disabled" % other), "a second download")
        self.assertIn("Another download", tab.text(self.row(MOBILE)))
        tab.click("#models-all", "Show less")
        self.assertTrue(tab.shown(self.row(E4B)), "a download stays in sight in the folded list")
        self.go("chat")
        self.go("models")
        self.press(E4B, "Stop")
        release.set()
        self.wait(lambda: not self.app.downloaders[E4B].busy())
        tab.click("#models-all")
        self.press(E4B, "Go on")
        self.wait(lambda: self.app.ready(E4B))
        tab.until(lambda: tab.shown(self.row(E4B) + " button", "Use"))
        self.assertEqual(self.app.in_use(), D, "a download does not switch")
        self.press(E4B, "Use")
        tab.says("#toast", E4B_NAME)
        tab.says("#model-now", E4B_NAME)
        tab.says("#state", E4B_NAME)
        self.assertEqual(self.app.in_use(), E4B)
        self.assertEqual(tab.prop("#chat-model", "value"), E4B)

    def test_4_download_error(self):
        tab = self.tab
        T.Fake.sha = "0" * 64
        self.show("models")
        tab.click("#models-all")
        self.press(E4B, "Download")
        tab.says(self.row(E4B) + " .alert", "damaged")
        tab.click("#models-all", "Show less")
        self.assertTrue(tab.shown(self.row(E4B)), "a failed download stays in sight")
        T.Fake.sha = None
        self.press(E4B, "Download")
        self.wait(lambda: self.app.ready(E4B))
        tab.until("!document.querySelector(%s)?.checkVisibility()" % json.dumps(self.row(E4B) + " .alert"))

    def test_4_delete(self):
        tab = self.tab
        self.get(E4B)
        self.show("models")
        tab.click("#models-all")
        asking = lambda: tab.prop("#sure", "open")
        self.press(E4B, "Delete")
        tab.until(asking)
        self.assertIn("Delete Gemma 4 E4B", tab.text("#sure"))
        self.assertEqual(tab.focused(), "Cancel")
        tab.click("#sure button", "Cancel")
        self.assertFalse(asking())
        self.press(E4B, "Delete")
        tab.until(asking)
        tab.key("Escape")
        tab.until(lambda: not asking())
        self.assertTrue(self.app.ready(E4B))
        self.press(E4B, "Delete")
        tab.until(asking)
        tab.click("#sure-yes")
        tab.says("#toast", "is deleted")
        self.assertFalse(self.app.ready(E4B))
        tab.until(lambda: tab.shown(self.row(E4B) + " button", "Download"))
        self.assertEqual(tab.focused(), "models-title")

    def test_4_delete_the_model_in_use(self):
        tab = self.tab
        self.get(MOBILE)
        self.show("models")
        tab.click("#model-now button", "Delete")
        tab.says("#sure", "answers")
        tab.click("#sure-yes")
        tab.says("#model-now", MOBILE_NAME)
        self.assertEqual(self.app.in_use(), MOBILE)
        tab.click("#model-now button", "Delete")
        tab.says("#sure", "no model answers")
        tab.click("#sure-yes")
        tab.says("#model-now", "No model is in use")
        tab.says("#state", "No model yet")
        self.go("chat")
        self.assertTrue(tab.shown("#welcome-models"))
        self.assertTrue(tab.prop("#chat-model", "disabled"))
        self.assertFalse(tab.shown("#welcome-try"))
        tab.fill("#question", "hi")
        self.assertTrue(tab.prop("#chat-send", "disabled"))
        tab.click("#welcome-models")
        tab.until("document.body.dataset.page === 'models'")
        self.assertTrue(tab.shown(self.row(D) + " button", "Download"))

    def test_4_choice_in_the_chat_box(self):
        tab = self.tab
        self.show()
        self.assertTrue(tab.prop("#chat-model", "disabled"), "one model only")
        self.get(E4B)
        tab.until("!document.querySelector('#chat-model').disabled")
        tab.click("#question")
        tab.key("Tab")
        self.assertEqual(tab.focused(), "chat-model")
        tab.key("ArrowDown")
        tab.says("#toast", E4B_NAME)
        tab.says("#state", E4B_NAME)
        self.assertEqual(self.app.in_use(), E4B)
        self.assertEqual(tab.prop("#chat-model", "value"), E4B)

    def test_4_keyboard_keeps_its_place(self):
        tab = self.tab
        self.get(MOBILE)
        self.show("models")
        tab.click("#models-all")
        tab.js("[...document.querySelectorAll(%s)].find(b => b.textContent === 'Use').focus()"
               % json.dumps(self.row(MOBILE) + " button"))
        tab.key("Enter")
        tab.says("#model-now", MOBILE_NAME)
        tab.says("#toast", MOBILE_NAME)
        time.sleep(0.2)         # the browser takes the focus from a hidden element a little later
        self.assertEqual(tab.focused(), "models-title", "after \"Use\" the keyboard is nowhere")

    def test_4_thinking(self):
        """Every model has its switch; the chat of the page starts with it."""
        tab = self.tab
        now, other = "#model-now .pill input", self.row(E4B) + " .pill input"
        thinks = lambda name: self.app.settings.get()["think"][name]
        self.show("models")
        tab.click("#models-all")
        self.assertFalse(tab.shown(other), "a switch of a model that is not on the card")
        self.get(E4B)
        tab.until(lambda: tab.shown(other))
        self.assertEqual((tab.prop(now, "checked"), tab.prop(other, "checked")), (True, True))
        tab.click(self.row(E4B) + " .pill")
        tab.says("#toast", E4B_NAME + " (4-bit) answers without thinking now.")
        self.assertEqual((thinks(D), thinks(E4B)), (True, False))
        self.assertEqual((tab.prop(now, "checked"), tab.prop(other, "checked")), (True, False))
        self.go("chat")
        self.assertTrue(tab.prop("#chat-think", "checked"))
        self.go("models")
        self.press(E4B, "Use")
        tab.says("#model-now", E4B_NAME)
        self.assertFalse(tab.prop(now, "checked"))
        self.assertFalse(tab.prop("#chat-think", "checked"), "the chat starts with the switch of the model")
        tab.js("document.querySelector('%s').focus()" % now)
        tab.key(" ")
        tab.says("#toast", E4B_NAME + " (4-bit) thinks first now.")
        self.assertTrue(thinks(E4B))
        self.assertTrue(tab.js("document.activeElement === document.querySelector('%s')" % now), "the keyboard's place")
        tab.reload()
        self.assertTrue(tab.prop(now, "checked"))

    def test_4_thinking_does_not_jump_back(self):
        tab = self.tab
        self.show("models")
        real, now = self.app.set_settings, "#model-now .pill input"

        def slow(new):
            time.sleep(0.6)
            real(new)
        self.app.set_settings = slow
        tab.click("#model-now .pill")
        for _ in range(8):
            tab.poke()
            time.sleep(0.05)
            self.assertFalse(tab.prop(now, "checked"))
        self.wait(lambda: not self.app.settings.get()["think"][D])
        tab.says("#toast", "without thinking")
        self.assertFalse(tab.prop(now, "checked"))

    # ---- 5: the settings ----

    def told(self, sel):
        return "(document.querySelector('%s').closest('.set').querySelector('.told') || {}).textContent || ''" % sel

    def saved(self, sel, name, value):
        self.tab.until(lambda: self.app.settings.get()[name] == value, say="%s = %r" % (name, value))
        self.tab.until(self.told(sel) + ".startsWith('Saved')", say="'Saved' at " + sel)

    def test_5_every_field(self):
        tab = self.tab
        self.show("settings")
        for sel, name, text, value, key in (
                ("#s-reserve", "reserve_mb", "800", 800, "Enter"),
                ("#s-idle", "idle_minutes", "25", 25, "Tab"),
                ("#s-power", "power_price", "0,35", 0.35, "Enter"),
                ("#s-watts", "power_watts", "6.5", 6.5, "Enter"),
                ("#s-device", "device_price", "120", 120, "Enter"),
                ("#s-years", "device_years", "4", 4, "Enter"),
                ("#s-currency", "currency", "$", "$", "Enter")):
            tab.fill(sel, text)
            tab.key(key)
            self.saved(sel, name, value)
        for sel, name in (("#s-context", "context"), ("#s-read", "read_cores"), ("#s-write", "write_cores")):
            before = self.app.settings.get()[name]
            tab.choose(sel)
            tab.until(lambda: self.app.settings.get()[name] != before, say=name + " changed")
            tab.until(self.told(sel) + ".startsWith('Saved')")
            self.assertEqual(tab.prop(sel, "value"), str(self.app.settings.get()[name]))
        want = self.app.settings.get()
        tab.reload()
        shown = {"#s-reserve": "800", "#s-idle": "25", "#s-power": "0.35", "#s-watts": "6.5",
                 "#s-device": "120", "#s-years": "4", "#s-currency": "$", "#s-context": str(want["context"]),
                 "#s-read": str(want["read_cores"]), "#s-write": str(want["write_cores"])}
        self.assertEqual({sel: tab.prop(sel, "value") for sel in shown}, shown)

    def test_5_wrong_values(self):
        tab = self.tab
        self.show("settings")
        before = self.app.settings.get()
        for sel, text in (("#s-reserve", "10"), ("#s-reserve", "9000"), ("#s-reserve", "abc"),
                          ("#s-reserve", "500.5"), ("#s-reserve", ""), ("#s-idle", "-5"), ("#s-power", "6"),
                          ("#s-power", ""), ("#s-watts", "1e2"), ("#s-years", "0"), ("#s-currency", "12"),
                          ("#s-currency", "")):
            tab.fill(sel, text)
            tab.key("Enter")
            tab.until(self.told(sel) + ".startsWith('Not saved.')", say="a message for %s %r" % (sel, text))
            tab.poke()
        self.assertEqual(self.app.settings.get(), before)
        self.expected.append("400")             # the currency is checked by the app
        tab.fill("#s-reserve", "abc")
        tab.key("Tab")
        tab.until(self.told("#s-reserve") + ".includes('from 300 to 3,000')")
        tab.poke()
        time.sleep(0.2)
        self.assertEqual(tab.prop("#s-reserve", "value"), "abc", "the wrong text stays to be corrected")
        tab.fill("#s-reserve", "900")
        self.assertEqual(tab.js(self.told("#s-reserve")), "", "the message goes when typing")
        tab.key("Enter")
        self.saved("#s-reserve", "reserve_mb", 900)

    def test_5_wrong_value_is_marked_for_screen_readers(self):
        tab = self.tab
        self.show("settings")
        tab.fill("#s-reserve", "abc")
        tab.key("Enter")
        tab.until(self.told("#s-reserve") + ".startsWith('Not saved.')")
        self.assertEqual(tab.js("document.querySelector('#s-reserve').getAttribute('aria-invalid')"), "true")

    def test_5_typing_is_not_overwritten(self):
        tab = self.tab
        self.show("settings")
        tab.fill("#s-idle", "4")
        self.app.settings.set({"idle_minutes": 33, "reserve_mb": 1000})
        tab.until("document.querySelector('#s-reserve').value === '1000'")
        self.assertEqual(tab.prop("#s-idle", "value"), "4")
        tab.type("5")
        tab.key("Enter")
        self.saved("#s-idle", "idle_minutes", 45)

    def test_5_copy_address(self):
        tab = self.tab
        browser.call("Browser.grantPermissions", {"origin": self.url.rstrip("/"), "browserContextId": tab.context,
                                                  "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]})
        self.show("settings")
        for name in ("api-url", "api-model"):
            tab.click("[data-copy=%s]" % name)
            tab.says("#toast", "Copied.")
            self.assertEqual(tab.js("navigator.clipboard.readText()"), tab.text("#" + name))
        self.assertEqual(tab.text("#api-model"), D)

    def test_5_word_list(self):
        tab = self.tab
        self.show("settings")
        tab.click("summary", "Build a list")
        tab.until("document.querySelector('#scripts input:checked') && !document.querySelector('#list-start').disabled")
        tab.click("textarea[name=extra]")
        tab.type("Zyzzy")
        tab.click("#list-start")
        tab.until(lambda: self.app.settings.get()["word_list"] != "all", say="the list in use")
        name = self.app.settings.get()["word_list"]
        tab.says("#list-note", "It is in use.")
        tab.until("document.querySelector('#s-list').value === %s" % json.dumps(name))
        tab.choose("#s-list", "ArrowUp")
        self.saved("#s-list", "word_list", "all")
        # nothing ticked: a message
        tab.click("#scripts input:checked")
        self.expected.append("400")
        tab.click("#list-start")
        tab.says("#list-note", "at least one")

    def test_5_extra_words_stay(self):
        tab = self.tab
        self.show("settings")
        tab.click("summary", "Build a list")
        tab.click("textarea[name=extra]")
        tab.type("my own word")
        self.go("chat")
        self.go("settings")
        self.assertEqual(tab.prop("textarea[name=extra]", "value"), "my own word",
                         "the extra words are lost by a look at another page")
        tab.size(1000, 500)         # as when a phone's keyboard opens
        time.sleep(0.4)
        self.assertEqual(tab.prop("textarea[name=extra]", "value"), "my own word")

    def test_5_cores(self):
        tab = self.tab
        self.show("settings")
        tab.until("!document.querySelector('#cores-start').disabled")
        tab.click("#cores-start")
        tab.until(lambda: self.app.coretest.result, wait=20, say="the core test")
        tab.until(lambda: tab.shown("#cores-use"))
        self.assertIn("★", tab.text("#cores-result"))
        use = self.app.coretest.result["use"]
        self.assertIn("Use %s for reading" % (use["read"] or "Auto"), tab.text("#cores-use"))
        tab.click("#cores-use")
        tab.says("#toast", "Saved.")
        tab.until("document.querySelector('#s-read').value === '%d' && document.querySelector('#s-write').value === '%d'"
                  % (use["read"], use["write"]))
        self.assertEqual((self.app.settings.get()["read_cores"], self.app.settings.get()["write_cores"]),
                         (use["read"], use["write"]))

    def test_5_pi_test(self):
        tab = self.tab
        program = os.path.join(self.m.dir, "pibench")
        with open(program, "w") as f:
            f.write("#!/bin/sh\nsleep 0.5\necho '{\"test\": \"ram_read\", \"threads\": 1, \"gbs\": 9.5}'\n")
        os.chmod(program, 0o755)
        self.app.tests.pibench = program
        card = os.path.join(self.m.dir, "card")
        with open(card, "wb") as f:
            f.write(os.urandom(4 << 20))
        self.app.tests.model_path = lambda: card
        self.show("settings")
        tab.click("#test-start")
        tab.says("#test-now", "Running")
        self.assertTrue(tab.prop("#test-start", "disabled"))
        tab.until("!document.querySelector('#test-start').disabled", wait=20, say="the end of the test")
        self.assertIn("9.5 GB/s", tab.text("#test-result"))
        tab.click("#test-result summary")
        self.assertIn("Card", tab.text("#test-result .pair"))
        self.assertFalse(tab.prop("#test-start", "disabled"))

    def test_5_debug_switch(self):
        tab = self.tab
        self.show("settings")
        usual = tab.text("#debug-left")
        tab.click("#debug")
        tab.says("#debug-left", "turns itself off in 24 h")
        tab.says("#toast", "is on")
        self.assertTrue(self.app.debug.on())
        tab.reload()
        self.assertTrue(tab.prop("#debug", "checked"))
        tab.click("#debug")
        tab.until("!document.querySelector('#debug').checked")
        tab.until(lambda: not self.app.debug.on(), say="debug off")
        tab.until("document.querySelector('#debug-left').textContent === %s" % json.dumps(usual))

    # ---- 6: activity and cost ----

    def test_6_requests(self):
        tab = self.tab
        self.show("activity")
        self.assertIn("No requests yet", tab.text("#requests"))
        self.assertFalse(tab.shown("#requests-all"))
        self.go("chat")
        self.ask("hello")
        self.go("activity")
        rows = lambda: tab.js("document.querySelectorAll('#requests tr').length - 1")
        tab.until(lambda: rows() == 1)
        self.assertIn("chat", tab.text("#requests"))
        for _ in range(7):
            self.m.ask("hi")
        tab.until(lambda: tab.shown("#requests-all", "Show all (8)"))
        self.assertEqual(rows(), 6)
        tab.click("#requests-all")
        self.assertEqual(rows(), 8)
        tab.poke()
        tab.click("#requests-all", "Show less")
        self.assertEqual(rows(), 6)
        tab.click("#layers-fold summary")
        self.assertEqual(tab.js("document.querySelectorAll('#layers li').length"), 35)
        self.assertIn("Writing", tab.text("#activity .facts"))

    def test_6_cost(self):
        tab = self.tab
        self.m.ask("hi")
        self.show("activity")
        self.assertTrue(tab.shown("#cost-ask"))
        self.assertFalse(tab.shown("#cost-zero"))
        tab.click("#cost-ask a")
        tab.until("document.body.dataset.page === 'settings'")
        tab.fill("#s-power", "0.3")
        tab.key("Enter")
        self.saved("#s-power", "power_price", 0.3)
        self.go("activity")
        tab.until(lambda: tab.shown("#cost table"))
        self.assertFalse(tab.shown("#cost-ask"))
        tab.says("#cost-note", "answer")
        tab.click("#cost-zero")
        tab.until("document.querySelector('#sure').open")
        tab.click("#sure button", "Cancel")
        self.assertEqual(self.app.total["answers"], 1)
        tab.click("#cost-zero")
        tab.until("document.querySelector('#sure').open")
        tab.click("#sure-yes")
        tab.says("#toast", "Counting from zero")
        tab.says("#cost-note", "0 answers")
        self.assertEqual(self.app.total["answers"], 0)

    def test_6_charts(self):
        tab = self.tab
        self.show("activity")
        point = {"t": int(time.time()) - 60, "room": 2 * T.GB, "model_resident": T.GB, "temp_c": 50.0}
        self.app.history.append(point)
        tab.poke()
        tab.says("#chart-room", "Shown after a minute")
        self.app.history.append(dict(point, t=point["t"] + 60, room=3 * T.GB, temp_c=55.0))
        tab.until("document.querySelectorAll('.chart svg path').length === 2")
        self.assertIn("now 3.0 GB", tab.js("document.querySelector('#chart-room').textContent"))
        x, y = tab.place("#chart-room svg")
        left = tab.js("document.querySelector('#chart-room svg').getBoundingClientRect().x")
        tab.mouse("mouseMoved", left + 45, y)
        tab.until("document.querySelector('#chart-room').textContent.includes('1 min ago: 2.00 GB')")
        tab.mouse("mouseMoved", 2, 2)
        tab.until("document.querySelector('#chart-room').textContent.includes('now 3.0 GB')")
        tab.click("summary", "As a table")
        self.assertEqual(tab.js("document.querySelectorAll('#history tr').length"), 3)

    # ---- 7: the app stops, the engine fails ----

    def test_7_no_connection(self):
        tab = self.tab
        self.show()
        self.ask("before")
        port = self.m.port
        dashboard = self.m.servers.pop(0)
        dashboard.shutdown()
        dashboard.server_close()
        self.expected += ["ERR_CONNECTION_REFUSED", "ERR_EMPTY_RESPONSE"]
        tab.says("#offline", "No connection to the app")
        tab.says("#state", "No connection")
        tab.fill("#question", "while away")
        self.assertTrue(tab.prop("#chat-send", "disabled"))
        tab.key("Enter")
        self.assertEqual(tab.prop("#question", "value"), "while away", "the text is kept")
        self.go("models")
        tab.click("#model-now .pill")
        tab.says("#toast", "Not saved. No connection")
        self.assertTrue(tab.prop("#model-now .pill input", "checked"), "the switch shows the truth again")
        self.assertTrue(self.app.settings.get()["think"][D])
        self.go("settings")
        tab.fill("#s-idle", "20")
        tab.key("Enter")
        tab.until(self.told("#s-idle") + ".includes('No connection')")
        back = T.serve(T.server.make_server(self.app, ("127.0.0.1", port), True, T.server.Dashboard))
        self.m.servers.insert(0, back)
        tab.until("document.querySelector('#offline').hidden")
        self.go("chat")
        self.assertFalse(tab.prop("#chat-send", "disabled"))
        tab.click("#chat-send")
        self.answered()
        self.assertEqual(tab.js("document.querySelectorAll('.said').length"), 2)

    def test_7_engine_error(self):
        tab = self.tab
        self.show()
        os.environ["FAKE_CRASH"] = os.path.basename(self.app.converter.out)
        self.addCleanup(os.environ.pop, "FAKE_CRASH", None)
        self.app.engine.restart()
        tab.until("!document.querySelector('#engine-problem').hidden")
        self.assertIn("bad", tab.prop("#state", "className"))
        del os.environ["FAKE_CRASH"]
        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        self.ask("CRASH")
        self.assertTrue(tab.shown(".said .alert"))
        self.assertTrue(tab.shown(".said .foot button", "Try again"))
        self.app.model_problem = "A made-up problem of the model."
        tab.says("#model-problem", "made-up")
        self.app.model_problem = ""
        tab.until("document.querySelector('#model-problem').hidden")

    def test_7_message_goes_when_the_engine_is_back(self):
        tab = self.tab
        self.show()
        os.environ["FAKE_CRASH"] = os.path.basename(self.app.converter.out)
        self.addCleanup(os.environ.pop, "FAKE_CRASH", None)
        self.app.engine.restart()
        tab.until("!document.querySelector('#engine-problem').hidden")
        del os.environ["FAKE_CRASH"]
        self.wait(lambda: self.app.engine.status()["state"] == "ready")
        tab.until("document.querySelector('#engine-problem').hidden", wait=3,
                  say="the red message to go: the engine runs again")

    # ---- 8: light and dark ----

    def test_8_like_the_system(self):
        tab = self.tab
        for scheme, other in (("light", "dark"), ("dark", "light")):
            tab.scheme(scheme)
            self.show()
            self.assertEqual(tab.js("document.documentElement.dataset.theme"), scheme)
            back = tab.js("getComputedStyle(document.body).backgroundColor")
            tab.scheme(other)
            tab.until("document.documentElement.dataset.theme === %s" % json.dumps(other))
            self.assertNotEqual(tab.js("getComputedStyle(document.body).backgroundColor"), back)

    def test_8_inside_another_page(self):
        tab = self.tab
        inner = "document.querySelector('iframe').contentDocument"
        for colour, theme, system in (("#111318", "dark", "light"), ("#fafafa", "light", "dark"),
                                      ("rgb(17, 19, 24)", "dark", "light")):
            tab.scheme(system)
            tab.open(self.url + "theme.js")         # any file of the same address serves as the outer page
            tab.js("""const root = document.documentElement;
                root.style.setProperty('--primary-background-color', %s);
                const f = document.createElement('iframe'); f.src = '/'; f.width = 900; f.height = 600;
                document.body.replaceChildren(f);""" % json.dumps(colour))
            tab.until("!!%s?.body?.dataset.page" % inner)
            tab.until("%s.documentElement.dataset.theme === %s" % (inner, json.dumps(theme)))
        # the outer page changes its theme while the page is open
        tab.js("document.documentElement.style.setProperty('--primary-background-color', 'white')")
        tab.js("%s.dispatchEvent(new Event('visibilitychange'))" % inner)
        tab.until("%s.documentElement.dataset.theme === 'light'" % inner)

    # ---- 9: narrow and wide ----

    AUDIT = r"""(() => {
      const out = [], W = document.documentElement.clientWidth;
      const name = e => e.tagName.toLowerCase() + (e.id ? "#" + e.id : e.classList.length ? "." + e.classList[0] : "")
        + " “" + (e.innerText || e.value || "").trim().replace(/\s+/g, " ").slice(0, 30) + "”";
      const seen = e => e.checkVisibility({checkVisibilityCSS: true, checkOpacity: true}) && !e.closest(".spoken, svg");
      // the part of an element that its scrolling and clipping parents let through
      const clipped = e => {
        let r = e.getBoundingClientRect(), a = [r.left, r.top, r.right, r.bottom];
        for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) {
          const s = getComputedStyle(p), q = p.getBoundingClientRect();
          if (s.overflowX !== "visible") { a[0] = Math.max(a[0], q.left); a[2] = Math.min(a[2], q.right); }
          if (s.overflowY !== "visible") { a[1] = Math.max(a[1], q.top); a[3] = Math.min(a[3], q.bottom); }
        }
        return a;
      };
      if (document.documentElement.scrollWidth > W) out.push("the page scrolls sideways: " + document.documentElement.scrollWidth);
      const all = [...document.body.querySelectorAll("*")].filter(seen);
      for (const e of all) {
        const a = clipped(e), s = getComputedStyle(e);
        if (a[2] > a[0] && (a[2] > W + 1 || a[0] < -1)) out.push("wider than the window: " + name(e));
        const own = [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim()) || e.tagName === "BUTTON";
        if (own && e.clientWidth && e.tagName !== "TEXTAREA" && e.tagName !== "SELECT" && e.scrollWidth > e.clientWidth + 1
            && !["auto", "scroll"].includes(s.overflowX) && s.textOverflow !== "ellipsis")
          out.push((s.overflowX === "visible" ? "text runs out of its box: " : "text cut off: ") + name(e));
        if (e.matches("input[type=text]") && e.scrollWidth > e.clientWidth + 1 && s.textOverflow !== "ellipsis")
          out.push("text of a field cut off: " + name(e));
        // text outside a parent that hides or scrolls it sideways without being meant to
        if (own) {
          const r = e.getBoundingClientRect();
          for (let p = e.parentElement; p && p !== document.body; p = p.parentElement) {
            const ps = getComputedStyle(p), q = p.getBoundingClientRect();
            if (["auto", "scroll"].includes(ps.overflowX)) break;
            if (ps.overflowX !== "visible" && ps.textOverflow !== "ellipsis" && r.right > q.right + 1) {
              out.push("text cut off by its parent: " + name(e));
              break;
            }
          }
        }
      }
      const open = document.querySelector("dialog[open]");
      const controls = all.filter(e => e.matches("button, a.button, nav a, input, select, textarea, summary")
        && (!open || open.contains(e)));
      for (let i = 0; i < controls.length; i++) for (let j = i + 1; j < controls.length; j++) {
        const a = clipped(controls[i]), b = clipped(controls[j]);
        if (Math.min(a[2], b[2]) - Math.max(a[0], b[0]) > 1 && Math.min(a[3], b[3]) - Math.max(a[1], b[1]) > 1)
          out.push("overlap: " + name(controls[i]) + " and " + name(controls[j]));
      }
      return out;
    })()"""

    def nameless(self):
        roles = {"button", "link", "textbox", "combobox", "checkbox", "switch", "radio", "progressbar",
                 "DisclosureTriangle", "img", "dialog"}
        out = []
        for node in self.tab.call("Accessibility.getFullAXTree")["nodes"]:
            role = node.get("role", {}).get("value")
            if not node.get("ignored") and role in roles and not node.get("name", {}).get("value", "").strip():
                html = self.tab.call("DOM.getOuterHTML", {"backendNodeId": node["backendDOMNodeId"]})
                out.append("no name (%s): %s" % (role, html["outerHTML"][:100]))
        return out

    def fill_the_pages(self):
        """Something of everything, with long texts."""
        self.get(E4B)
        self.app.settings.set({"power_price": 0.3, "device_price": 150})
        for _ in range(7):
            self.m.ask("THINK")
        now = int(time.time())
        for i in range(4):
            self.app.history.append({"t": now - 90 + 30 * i, "room": 2 * T.GB, "model_resident": T.GB,
                                     "temp_c": 50.0 + i})
        results = demo.demo_results()
        self.app.tests.results = results
        self.app.coretest.result = T.coretest.summary(
            {(kind, c): [c + 9.0, c + 9.5] for kind in ("read", "write") for c in (1, 2, 3, 4, 0)})
        answer = ("# A heading\n\nA long address https://example.org/" + "a" * 90
                  + " and `" + "code" * 30 + "`.\n\n```\n" + "x = 1  # " + "long " * 40 + "\n```\n\n"
                  + "| one | two | three | four | five |\n|---|---|---|---|---|\n"
                  + "| " + " | ".join(["wordwordword"] * 5) + " |\n\n- item\n  - inner\n\n> " + "quote " * 30)
        return json.dumps({"think": None, "lines": [
            {"asked": "b" * 120, "said": answer, "thought": "t" * 200, "note": NAME + " · read 3 words", "problem": ""},
            {"asked": "second", "said": "", "thought": "", "note": "", "problem": "No connection to the app."}]})

    def test_9_layout(self):
        tab = self.tab
        chat = self.fill_the_pages()
        self.show()
        tab.js("sessionStorage.setItem('pi5-home-llm-chat', %s)" % json.dumps(chat))
        tab.js("localStorage.setItem('pi5-home-llm', JSON.stringify({'all models': true}))")
        tab.reload()
        faults = {}

        def look(where):
            for fault in tab.js(self.AUDIT) + self.nameless():
                faults.setdefault(fault, []).append(where)

        for width in (360, 768, 1280):
            tab.size(width, 800)
            for scheme in ("light", "dark"):
                tab.scheme(scheme)
                tab.until("document.documentElement.dataset.theme === %s" % json.dumps(scheme))
                for page in PAGES:
                    self.go(page)
                    tab.js("document.querySelectorAll('details').forEach(d => d.open = true)")
                    tab.js("window.scrollTo(0, 0)")
                    look("%s %d %s" % (page, width, scheme))
            self.go("models")
            tab.click("#model-now button", "Delete")
            tab.until("document.querySelector('#sure').open")
            look("dialog %d" % width)
            tab.key("Escape")
        self.assertEqual({k: (len(v), v[0]) for k, v in faults.items()}, {})

    def test_9_no_chat_and_no_model(self):
        tab = self.tab
        tab.size(360, 640)
        self.show()
        self.assertEqual(tab.js(self.AUDIT) + self.nameless(), [])
        tab.place("#chat-send") if not tab.prop("#chat-send", "disabled") else None
        tab.fill("#question", "a question\n" * 12)
        tab.place("#chat-send")
        self.app.remove_model(D)
        tab.until("!document.querySelector('#welcome-models').hidden")
        for page in PAGES:
            self.go(page)
            self.assertEqual(tab.js(self.AUDIT) + self.nameless(), [], page)


class ExpertsPageTest(PageTest):
    """A model with experts: its own setting and line."""
    ling = True

    def use_ling(self):
        with open(os.path.join(self.app.folder, T.LING_GGUF), "wb") as f:
            f.write(b"G" * 400)
        self.wait(lambda: self.app.ready(LING))
        self.app.use_model(LING)

    def test_5_memory_for_the_model(self):
        tab = self.tab
        self.show("settings")
        self.assertFalse(tab.shown("#s-expert"))
        self.use_ling()
        tab.until(lambda: tab.shown("#s-expert"))
        self.assertTrue(tab.shown("#lists-other"))
        self.assertFalse(tab.shown("#s-list"))
        tab.fill("#s-expert", "2500")
        tab.key("Enter")
        self.saved("#s-expert", "expert_mb", 2500)
        tab.reload()
        self.assertEqual(tab.prop("#s-expert", "value"), "2500")
        self.go("models")
        tab.says("#model-now", "of its parts are in memory")

    def test_5_thousands_mark(self):
        """The page writes "0 to 7,000 MB": "2,000" must not be saved as 2."""
        tab = self.tab
        self.use_ling()
        self.show("settings")
        tab.until(lambda: tab.shown("#s-expert"))
        tab.fill("#s-expert", "2,000")
        tab.key("Enter")
        tab.until(self.told("#s-expert") + " !== ''")
        self.assertIn(self.app.settings.get()["expert_mb"], (0, 2000))


class GooglePageTest(PageTest):
    """A model on Google's engine: its name, and what it does not have."""
    google = True

    def test_4_engine_label_and_missing_settings(self):
        tab = self.tab
        with open(os.path.join(self.app.folder, GOOGLE_STORED), "wb") as f:
            f.write(b"G" * 400)
        self.wait(lambda: self.app.ready(GOOGLE))
        tab.size(360, 800)
        self.show("settings")
        self.assertTrue(tab.shown("#s-read"))
        self.assertTrue(tab.shown("#s-list"))
        self.assertFalse(tab.shown("#cores-other"))
        self.app.use_model(GOOGLE)
        tab.until(lambda: tab.shown("#cores-other"))
        self.assertFalse(tab.shown("#s-read"))
        self.assertTrue(tab.shown("#lists-other"))
        self.assertFalse(tab.shown("#s-list"))
        self.go("models")
        tab.says("#model-now .badge", "In use")
        tab.says("#model-now .name", "(Google engine)")
        for page in PAGES:
            self.go(page)
            self.assertEqual(tab.js(self.AUDIT) + self.nameless(), [], page)
        tab.says("#state", "(Google engine)")
        self.assertTrue(tab.js("document.querySelector('.top h1').getBoundingClientRect().right"
                               " <= document.querySelector('#state').getBoundingClientRect().left"),
                        "the state is over the title")


def load_tests(loader, tests, pattern):
    """The later classes are only for their own tests, not for all of the first again."""
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(PageTest))
    for case in (ExpertsPageTest, GooglePageTest):
        suite.addTests(case(n) for n in loader.getTestCaseNames(case) if n in case.__dict__)
    return suite


if __name__ == "__main__":
    unittest.main()
