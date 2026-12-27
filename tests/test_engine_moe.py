"""The engine running the model with experts, by its JSON lines.

  MOE_FILE=ling.sme python3 -B tests/test_engine_moe.py           (builds with the C kernels)
  SME=./sme MOE_FILE=ling.sme python3 -B tests/test_engine_moe.py  (a built engine)

MOE_TEXT=file.txt: a long text in the chat format for test_long (else an invented one).
At temperature 0 every way of getting to a prompt must give the same words and the
same bits of the first word's chances. Skipped without MOE_FILE.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(TESTS), 'small_moe')
MODEL = os.environ.get('MOE_FILE')
sys.path.insert(0, os.path.join(ROOT, 'app'))
import chat_ling  # noqa: E402

LIMIT = os.environ.get('SME_MEM', '8G')
END_WORDS = (156892, 156895)
WANT = [198, 201, 205, 210, 300, 1000, 5000, 20000]     # words whose chances are compared
ROOMS = [f'The {name} is {n} steps wide and its lamp is number {n * 7}.'
         for n, name in enumerate('hall kitchen cellar attic porch study pantry garage'.split(), 3)]
SYSTEM = 'You help in a small house. ' + ' '.join(ROOMS * 3)


def tool(name, description, props=None, required=None):
    parameters = {'type': 'object', 'properties': props or {}}
    if required:
        parameters['required'] = required
    return {'type': 'function', 'function': {'name': name, 'description': description,
                                             'parameters': parameters}}


TOOLS = [tool('set_heater', 'Set the heater of a room to a temperature.',
              {'room': {'type': 'string'}, 'degrees': {'type': 'number'}}, ['room', 'degrees']),
         tool('set_mode', 'Choose the mode of the house.',
              {'mode': {'type': 'string', 'enum': ['home', 'away', 'night']}}, ['mode']),
         tool('lock_door', 'Lock the front door.')]


def render(*turns, tools=TOOLS, system=SYSTEM):
    messages = [{'role': 'system', 'content': system}]
    messages += [{'role': ('user', 'assistant')[i % 2], 'content': t} for i, t in enumerate(turns)]
    return chat_ling.render(messages, list(tools), False)


def head(tools=TOOLS, system=SYSTEM):
    return chat_ling.beginning([{'role': 'system', 'content': system}], list(tools), False)


def size(text):
    return len(text.encode())


QUESTION = 'Which of the rooms you know is the widest, and what is the number of its lamp?'


class Sme:
    def __init__(self, *options, context=8192, model=None):
        limit = []
        if shutil.which('systemd-run'):
            limit = ['systemd-run', '--quiet', '--scope', '-p', 'MemoryMax=' + LIMIT,
                     '-p', 'MemorySwapMax=0']
        self.p = subprocess.Popen(limit + [Engine.sme, 'run', model or Engine.model, '-c', str(context),
                                           *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding='utf-8')
        self.number = 0
        self.other = []                 # lines that were not the answer waited for

    def send(self, **fields):
        self.p.stdin.write(json.dumps(fields) + '\n')
        self.p.stdin.flush()

    def line(self):
        line = self.p.stdout.readline()
        if not line:
            raise AssertionError('the engine ended with %s' % self.p.wait())
        return json.loads(line)

    def start(self, **fields):
        self.number += 1
        self.send(**dict(fields, id=self.number))
        return self.number

    def rest(self, number, seen=None):
        tokens, text = [], ''
        while True:
            d = self.line()
            if d.get('id') != number or 'cmd' in d or 'debug' in d:
                self.other.append(d)
            elif 'token' in d:
                if d['token'] >= 0:
                    tokens.append(d['token'])
                text += d['text']
                if seen:
                    seen(len(tokens))
            else:
                return dict(d, tokens=tokens, text=text)

    def ask(self, text, **fields):
        fields = dict({'max': 30, 'temp': 0, 'want': WANT}, **fields)
        return self.rest(self.start(text=text, **fields))

    def cmd(self, name, **fields):
        number = self.start(cmd=name, **fields)
        while True:
            d = self.line()
            if d.get('id') == number and d.get('cmd') == name:
                return d
            self.other.append(d)

    def status(self, key):
        with open('/proc/%d/status' % self.p.pid) as f:
            return next(int(l.split()[1]) // 1024 for l in f if l.startswith(key))

    def close(self):
        self.p.stdin.close()
        self.p.wait(60)


def answer(r):
    return r['tokens'], r['text'], r.get('first_logprobs')


@unittest.skipUnless(MODEL, 'set MOE_FILE to a prepared file to test the engine with it')
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.sme = os.environ.get('SME')
        if not cls.sme:
            subprocess.run(['make', '-s', '-C', os.path.join(ROOT, 'engine'), 'REF=1', 'OUT=' + cls.dir],
                           check=True)
            cls.sme = os.path.join(cls.dir, 'sme')
        # a link, so that the use file is written here and not beside the model
        cls.model = os.path.join(cls.dir, 'model.sme')
        os.symlink(os.path.abspath(MODEL), cls.model)
        cls.text = render(QUESTION)
        s = Sme()
        cls.ref = answer(s.ask(cls.text))
        s.close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def engine(self, *options, **more):
        s = Sme(*options, **more)
        self.addCleanup(s.close)
        return s

    def same(self, r, ref=None):
        self.assertEqual(answer(r), ref or self.ref)

    def test_room(self):
        for mb in ('200', '1500'):
            s = self.engine('-m', mb)
            r = s.ask(self.text)
            self.same(r)
            self.assertLessEqual(r['experts']['ram'], max(64, int(mb) * 10 ** 6 // 1327104))
            self.assertGreater(r['experts']['loads'], 0)

    def test_word_by_word(self):
        s = self.engine()
        cuts = [i for i, c in enumerate(self.text) if c == ' ']
        cuts = cuts[::12] + cuts[-25:]
        read = 0
        for at in sorted(set(cuts)):
            r = s.ask(self.text[:at], max=1, want=[])
            read += r['prompt_n'] - r['cached_n']
        r = s.ask(self.text)
        self.same(r)
        self.assertGreater(r['cached_n'], r['prompt_n'] - 20)
        self.assertLess(read, r['prompt_n'] * 3 // 2)

    def test_thinking_switched(self):
        """Only the line about thinking and what follows is read again."""
        beginning, mark = head(), size(head())
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': QUESTION}]
        on = chat_ling.render(messages, TOOLS, True)
        self.assertTrue(on.startswith(beginning) and self.text.startswith(beginning))
        s = self.engine()
        ref = answer(s.ask(on, mark=mark))
        t = self.engine()
        self.same(t.ask(self.text, mark=mark))
        r = t.ask(on, mark=mark)
        self.same(r, ref)
        self.assertGreater(r['cached_n'], r['prompt_n'] - 60)
        r = t.ask(self.text, mark=mark)
        self.same(r)
        self.assertGreater(r['cached_n'], r['prompt_n'] - 60)

    def test_marks_save_load(self):
        state = os.path.join(self.dir, 'state')
        beginning, mark = head(), size(head())
        self.assertEqual(self.text[:len(beginning)], beginning)
        a = self.engine()
        first = a.ask(beginning, max=1, mark=mark, want=[])
        self.assertEqual(first['cached_n'], 0)
        n = first['prompt_n']
        again = a.ask(beginning, max=1, mark=mark, want=[])
        self.assertEqual((again['cached_n'], again['tokens']), (n, first['tokens']))
        self.assertEqual(a.ask(beginning, max=0, mark=mark)['n'], 0)
        self.assertTrue(a.cmd('save', file=state)['ok'])
        # after a long answer the beginning alone is still there, without reading
        r = a.ask(self.text, mark=mark)
        self.assertEqual(r['cached_n'], n)
        self.same(r)
        kept = a.ask(beginning, max=1, mark=mark, want=[])
        self.assertEqual(kept['cached_n'], n)
        self.assertTrue(a.cmd('save', file=state + '2')['ok'])
        with open(state, 'rb') as f, open(state + '2', 'rb') as g:
            self.assertEqual(f.read(), g.read())

        b = self.engine()
        self.assertTrue(b.cmd('load', file=state)['ok'])
        held = b.cmd('held', text=self.text)
        self.assertEqual(held['same'], n)
        self.assertEqual(b.cmd('held', text=beginning)['same'], n)
        r = b.ask(self.text, mark=mark)
        self.assertEqual(r['cached_n'], n)
        self.same(r)
        with open(state, 'r+b') as f:       # made with another model file
            f.seek(24)
            f.write(b'\0' * 8)
        self.assertFalse(b.cmd('load', file=state)['ok'])

    def test_second_chat(self):
        first = 'Tell me about the kitchen. ' + ' '.join(ROOMS[:6])   # long enough to be worth keeping
        s = self.engine()
        a = s.ask(render(first), mark=size(head()))
        follow = render(first, a['text'], 'And the cellar?')
        fresh = self.engine()
        ref = answer(fresh.ask(follow))
        n = s.ask(head(), max=0, mark=size(head()))['prompt_n']
        other = s.ask(self.text, mark=size(head()))        # same beginning, another conversation
        self.same(other)
        self.assertEqual(other['cached_n'], n)
        r = s.ask(follow, mark=size(head()))
        self.same(r, ref)
        self.assertGreaterEqual(r['cached_n'], a['prompt_n'])
        r = s.ask(render('Unrelated.', tools=(), system='Be brief.'))
        self.assertEqual(r['cached_n'], 0)

    def test_cancel_while_reading(self):
        long = render(QUESTION, system=' '.join(ROOMS * 12))
        s = self.engine()
        ref = answer(s.ask(long))
        s.close()
        s = self.engine()
        number = s.start(text=long, max=30, temp=0, want=WANT)
        time.sleep(1.0)
        since = time.time()
        s.send(id=number, cmd='stop')
        r = s.rest(number)
        waited = time.time() - since
        print('\n      stopped %.2f s after "stop", %d words to read' % (waited, r['prompt_n']))
        self.assertTrue(r.get('stopped'))
        self.assertEqual(r['n'], 0)
        self.assertLess(waited, 2.0)
        r = s.ask(long)
        self.same(r, ref)

    def test_room_while_writing(self):
        s = self.engine()
        ref = answer(s.ask(self.text, max=60))
        s.close()
        s = self.engine('-m', '1500')

        def change(count):
            if count in (3, 20):
                s.send(cmd='room', mb=100 if count == 3 else 3000)
        number = s.start(text=self.text, max=60, temp=0, want=WANT)
        r = s.rest(number, change)
        self.same(r, ref)
        rooms = [d for d in s.other if d.get('cmd') == 'room']
        self.assertEqual([(d['ok'], d['id']) for d in rooms], [(True, None)] * len(rooms))
        self.assertEqual(len(rooms), min(2, sum(r['n'] >= c for c in (3, 20))))
        self.assertLessEqual(rooms[0]['experts']['ram'], 75)

    def test_quiet_wake(self):
        s = self.engine('-m', '800')
        self.same(s.ask(self.text))
        before = s.status('RssAnon')
        quiet = s.cmd('quiet')
        self.assertEqual((quiet['ok'], quiet['experts']), (True, {'ram': 0}))
        print('\n      anonymous memory %d MB, quiet %d MB' % (before, s.status('RssAnon')))
        self.assertEqual(s.cmd('room', mb=900)['experts'], {'ram': 0})
        time.sleep(1.5)
        self.assertEqual(s.cmd('room', mb=900)['experts'], {'ram': 0})       # still nothing loaded
        self.assertTrue(os.path.exists(self.model + '.use'))
        self.assertTrue(s.cmd('wake')['ok'])
        while True:                             # said once, when the loading is over
            d = s.line()
            if d.get('cmd') == 'warm':
                break
        self.assertGreater(d['experts']['ram'], 100)
        self.assertEqual(s.cmd('preload')['ok'], True)
        self.same(s.ask(self.text))

    def test_forced(self):
        s = self.engine()
        cases = [(TOOLS[0], 'Make the study 21 degrees warm.'), (TOOLS[1], 'We are leaving now.'),
                 (TOOLS[2], 'Lock up, please.')]
        for one, question in cases:
            name = one['function']['name']
            r = s.ask(render(question), max=80, choices=chat_ling.choices_calls([one]))
            print('\n      %r' % r['text'])
            self.assertTrue(r.get('complete'))
            _, calls = chat_ling.parse_calls(r['text'], [name], False, [one])
            self.assertEqual([c[0] for c in calls], [name])
            self.assertFalse(set(r['tokens']) & set(END_WORDS))
        r = s.ask(render('Lock up, please.'), max=80, choices=chat_ling.choices_calls(TOOLS))
        _, calls = chat_ling.parse_calls(r['text'], None, False, TOOLS)
        print('      %r' % r['text'])
        self.assertEqual(len(calls), 1)

    def test_end_and_other(self):
        s = self.engine()
        r = s.ask(render('Say only: yes.'), max=400, want=[])
        self.assertLess(r['n'], 400)
        self.assertFalse(set(r['tokens']) & set(END_WORDS))
        self.assertNotIn('<|', r['text'])
        self.assertEqual((r['draft_n'], r['draft_ok']), (0, 0))
        r = s.ask(self.text, temp=1.0, seed=3, draft=4, debug=1, **{'try': {'loaders': 3, 'debug': 1}})
        kinds = {d.get('debug') for d in s.other}
        self.assertIn('pass', kinds)
        self.assertTrue(any('experts' in d.get('v', {}) for d in s.other if d.get('debug') == 'pass'))

    def test_long(self):
        path = os.environ.get('MOE_TEXT')
        if path:
            with open(path, encoding='utf-8') as f:
                long = f.read()
        else:
            long = render(QUESTION, system=' '.join(ROOMS * 20))
        cut = long.index(chat_ling.ROLE_END) + len(chat_ling.ROLE_END)
        s = self.engine(context=32768)
        r = s.ask(long)
        ref = answer(r)
        print('\n      %d words read in %.1f s, peak %d MB, anonymous %d MB' %
              (r['prompt_n'], r['read_s'], s.status('VmHWM'), s.status('RssAnon')))
        one = s.status('RssAnon')
        t = s.ask(long.replace('<role>SYSTEM</role>', '<role>SYSTEM</role>Note. ', 1),
                  mark=size(long[:cut]) + 6, max=2)
        print('      two full chats: anonymous %d MB (+%d)' % (s.status('RssAnon'), s.status('RssAnon') - one))
        self.assertEqual(t['cached_n'], 0)
        s.close()
        s = self.engine('-m', '200', context=32768)
        self.same(s.ask(long, mark=size(long[:cut])), ref)


if __name__ == '__main__':
    unittest.main(verbosity=2)
