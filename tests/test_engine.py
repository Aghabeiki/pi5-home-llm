"""The engine's main program.

  python3 -B tests/test_engine.py                      (parts that need no model)
  GEMMA_FILE=gemma.sme MOE_FILE=ling.sme python3 -B tests/test_engine.py

It is built with the C kernels. With CC_ARM and QEMU (tools/env.sh) also the ARM
build is checked on a processor it cannot run on, and the cores of its threads.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(TESTS), 'small_moe')
ENGINE = os.path.join(ROOT, 'engine')
GEMMA = os.environ.get('GEMMA_FILE')
LING = os.environ.get('MOE_FILE')
LIMIT = os.environ.get('SME_MEM', '8G')
CC = os.environ.get('CC', 'gcc')
CC_ARM = os.environ.get('CC_ARM')
QEMU = os.environ.get('QEMU', 'qemu-aarch64-static')
sys.path.insert(0, os.path.join(ROOT, 'app'))
import chat_ling  # noqa: E402

SOURCES = ['model.c', 'convert.c', 'convert_phone.c', 'convert_moe.c', 'tokenizer.c', 'pool.c', 'moe.c',
           'moe_store.c', 'moe_list.c', 'kernels_ref.c']


def setUpModule():
    global DIR, SME, UNIT
    DIR = tempfile.mkdtemp()
    subprocess.run(['make', '-s', '-C', ENGINE, 'REF=1', 'OUT=' + DIR, 'sme'], check=True)
    SME, UNIT = os.path.join(DIR, 'sme'), os.path.join(DIR, 'unit')
    subprocess.run([CC, '-std=c11', '-O2', '-D_GNU_SOURCE=', '-march=native', '-I', ENGINE, '-o', UNIT,
                    os.path.join(TESTS, 'engine_unit.c'), *SOURCES, '-lm', '-pthread'], check=True, cwd=ENGINE)


def tearDownModule():
    shutil.rmtree(DIR)


def limited(command):
    if shutil.which('systemd-run'):
        return ['systemd-run', '--quiet', '--scope', '-p', 'MemoryMax=' + LIMIT, '-p', 'MemorySwapMax=0'] + command
    return command


def unit(*args):
    return subprocess.run(limited([UNIT, *args]), capture_output=True, text=True, check=True, timeout=120).stdout


class Parts(unittest.TestCase):
    def test_top_p_zero_is_the_best_word(self):
        self.assertEqual(unit('top_p'), '0\n')

    def test_stop_texts_count_in_the_answer_only(self):
        # inside a thought nothing is cut or held back
        self.assertEqual(unit('stops', '\n\n', 't:First\n\n', 't:then', 'a:Red\n', 'a:\nno'),
                         'First\n\nthenRed|1|1\n')
        # a text that begins in the thought does not count, one after it does
        self.assertEqual(unit('stops', 'ab', 't:xa', 'a:by', 'a:a', 'a:bz'), 'xaby|1|1\n')
        # what was held back goes out when a thought opens
        self.assertEqual(unit('stops', 'abc', 'a:xab', 't:<', 't:c'), 'xab<c|0|1\n')
        self.assertEqual(unit('stops', 'x', 'a: \n'), ' \n|0|0\n')

    def test_a_late_mark_is_text_where_the_prompt_opens_the_thought(self):
        self.assertEqual(unit('marks'), '11101110\n11100000\n')

    def test_a_long_read_says_how_far_it_is(self):
        self.assertEqual(unit('progress'), '{"id":7,"read":30,"of":100}\n')


@unittest.skipUnless(CC_ARM, 'set CC_ARM and QEMU to check the ARM build')
class Arm(unittest.TestCase):
    def test_processor_without_the_instructions(self):
        sme = os.path.join(DIR, 'sme-arm')
        subprocess.run([*shlex.split(CC_ARM), '-std=c11', '-O2', '-D_GNU_SOURCE=', '-mcpu=cortex-a76+fp16',
                        '-static', '-o', sme, 'engine.c', *SOURCES[:-1], 'kernels_arm.s', '-lm', '-pthread'],
                       check=True, cwd=ENGINE)
        for args in (['run', '/no/model'], []):
            old = subprocess.run([QEMU, '-cpu', 'cortex-a72', sme, *args], capture_output=True, text=True)
            self.assertEqual((old.returncode, old.stdout, old.stderr),
                             (78, '', 'This processor has no dot product or half precision instructions. '
                                      'A Raspberry Pi 5 is needed.\n'))
        self.assertEqual(subprocess.run([QEMU, '-cpu', 'cortex-a76', sme], capture_output=True).returncode, 2)

    def test_a_loader_thread_gets_all_cores(self):
        source, program = os.path.join(DIR, 'cores.c'), os.path.join(DIR, 'cores')
        with open(source, 'w') as f:
            f.write(CORES)
        subprocess.run([*shlex.split(CC_ARM), '-std=c11', '-O2', '-D_GNU_SOURCE=', '-static', '-I', ENGINE,
                        '-o', program, source, os.path.join(ENGINE, 'pool.c'), '-pthread'], check=True)
        out = subprocess.run([QEMU, program], capture_output=True, text=True, check=True).stdout.split()
        if len(os.sched_getaffinity(0)) > 1:
            self.assertEqual(out[0], '1')                   # what the new thread inherits
        self.assertEqual(out[1], str(len(os.sched_getaffinity(0))))


CORES = r'''
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include "pool.h"

static int cores(void)
{
    cpu_set_t set;
    pthread_getaffinity_np(pthread_self(), sizeof set, &set);
    return CPU_COUNT(&set);
}

static void *thread(void *arg)
{
    printf("%d ", cores());
    pool_unpin();
    printf("%d\n", cores());
    return arg;
}

int main(void)
{
    pool_start(2);
    pthread_t t;
    pthread_create(&t, NULL, thread, NULL);
    pthread_join(t, NULL);
    pool_stop();
    return 0;
}
'''


class Sme:
    def __init__(self, model, context=8192):
        # a link, so that the use file is written here and not beside the model
        link = os.path.join(DIR, os.path.basename(model))
        if not os.path.exists(link):
            os.symlink(os.path.abspath(model), link)
        self.p = subprocess.Popen(limited([SME, 'run', link, '-c', str(context)]), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, encoding='utf-8')
        self.number = 0

    def write(self, *lines):
        self.p.stdin.write(''.join(json.dumps(x) + '\n' for x in lines))
        self.p.stdin.flush()

    def line(self):
        line = self.p.stdout.readline()
        if not line:
            raise AssertionError('the engine ended with %s' % self.p.wait())
        return json.loads(line)

    def ask(self, text=None, **fields):
        """The last line of the reply, with "text" of all its pieces and the "read" lines."""
        self.number += 1
        if text is not None:
            fields = dict({'max': 30, 'temp': 0}, text=text, **fields)
        self.write(dict(fields, id=self.number))
        out, reads = '', []
        while True:
            d = self.line()
            if d.get('id') != self.number:
                continue
            if 'token' in d:
                out += d['text']
            elif 'read' in d:
                reads.append(d)
            elif 'debug' not in d:
                return dict(d, text=out, reads=reads)

    def close(self):
        self.p.stdin.close()
        self.p.wait(60)
        self.p.stdout.close()


def chat(*turns, system='You help in a small house.', thinking=False):
    """A chat in Gemma's form; the user and the model take turns."""
    out = '<bos><|turn>system\n%s%s<turn|>\n' % ('<|think|>\n' if thinking else '', system)
    for i, text in enumerate(turns):
        out += '<|turn>%s\n%s<turn|>\n' % (('user', 'model')[i % 2], text)
    return out + '<|turn>model\n'


def notes(subject, count):
    """10 to 12 words a note."""
    return ''.join('Note %d: the %s number %d is kept on shelf %d.\n' % (i, subject, i, i % 7)
                   for i in range(count))


HOUSE = notes('blue box', 25)       # the system text of two conversations
MARK = len(chat(system=HOUSE).rsplit('<|turn>model', 1)[0].encode())


@unittest.skipUnless(GEMMA, 'set GEMMA_FILE to a prepared Gemma file')
class Gemma(unittest.TestCase):
    def engine(self, **more):
        s = Sme(GEMMA, **more)
        self.addCleanup(s.close)
        return s

    def test_two_conversations_with_the_same_beginning(self):
        first = notes('red cup', 12) + 'Which shelf is cup number 9 on?'
        second = notes('old key', 8) + 'Which shelf is key number 3 on?'
        s = self.engine()
        a = s.ask(chat(first, system=HOUSE), mark=MARK)
        b = s.ask(chat(second, system=HOUSE), mark=MARK)
        self.assertGreater(b['cached_n'], a['prompt_n'] // 2)
        next_a = chat(first, a['text'], 'And cup number 4?', system=HOUSE)
        next_b = chat(second, b['text'], 'And key number 5?', system=HOUSE)
        x = s.ask(next_a, mark=MARK)
        y = s.ask(next_b, mark=MARK)
        # only the new words are read
        self.assertGreaterEqual(x['cached_n'], a['prompt_n'] - 2)
        self.assertGreaterEqual(y['cached_n'], b['prompt_n'] - 2)
        for text, r in ((next_a, x), (next_b, y)):
            fresh = self.engine().ask(text, mark=MARK)
            self.assertEqual(r['text'], fresh['text'])

    def test_saving_the_beginning_does_not_cut_the_conversation(self):
        state, other = os.path.join(DIR, 'kept'), os.path.join(DIR, 'kept-fresh')
        beginning = chat(system=HOUSE).rsplit('<|turn>model', 1)[0]
        question = notes('red cup', 12) + 'Which shelf is cup number 9 on?'
        s = self.engine()
        a = s.ask(chat(question, system=HOUSE), mark=MARK)
        follow = chat(question, a['text'], 'And cup number 4?', system=HOUSE)
        kept = s.ask(beginning, max=1)
        self.assertEqual(kept['cached_n'], kept['prompt_n'] - 1)
        self.assertTrue(s.ask(cmd='save', file=state)['ok'])
        x = s.ask(follow, mark=MARK)
        self.assertGreaterEqual(x['cached_n'], a['prompt_n'] - 2)
        fresh = self.engine()
        self.assertEqual(x['text'], fresh.ask(follow, mark=MARK)['text'])
        # the file holds the beginning alone, the same as from a chat that only read it
        fresh = self.engine()
        fresh.ask(beginning, max=1)
        fresh.ask(cmd='save', file=other)
        with open(state, 'rb') as f, open(other, 'rb') as g:
            self.assertEqual(f.read(), g.read())

    def test_room_is_taken_before_a_waiting_request(self):
        s = self.engine()
        s.write({'id': 1, 'text': chat('Say yes.'), 'max': 3}, {'id': 2, 'cmd': 'room', 'mb': 100})
        first = s.line()
        self.assertEqual((first.get('id'), first.get('cmd'), first['ok']), (2, 'room', False))
        while not s.line().get('done'):
            pass

    def test_a_long_read_says_how_far_it_is(self):
        s = self.engine()
        short = s.ask(chat('Say yes.'), max=2)
        self.assertEqual(short['reads'], [])
        r = s.ask(chat(notes('green lamp', 350) + 'Count them.'), max=1)
        if r['read_s'] < 2.5:
            self.skipTest('read in %.1f s: too fast to say anything' % r['read_s'])
        done = [d['read'] for d in r['reads']]
        self.assertTrue(done and done == sorted(set(done)) and done[-1] < r['prompt_n'], done)
        self.assertEqual({d['of'] for d in r['reads']}, {r['prompt_n']})
        self.assertLessEqual(len(done), r['read_s'] / 2 + 1)

    def test_a_stop_text_does_not_end_the_thought(self):
        s = self.engine()
        r = s.ask(chat('Name three colours.', thinking=True), max=60, stop=['\n'])
        self.assertGreater(r['n'], 40)
        self.assertIn('\n', r['text'])


@unittest.skipUnless(LING, 'set MOE_FILE to a prepared Ling file')
class Ling(unittest.TestCase):
    def test_a_copy_keeps_the_size_of_a_longer_chat(self):
        link = os.path.join(DIR, 'copy.sme')
        os.symlink(os.path.abspath(LING), link)
        self.assertEqual(unit('copy', link), '1 100 600\n')

    def test_knobs(self):
        s = Sme(LING)
        self.addCleanup(s.close)
        r = s.ask('Hello', **{'try': {'prefetch': 0}})
        self.assertEqual(r['error'], 'try: prefetch does nothing with this model')
        words = {'role': 'user', 'content': 'Say the alphabet.'}
        text = chat_ling.render([words], [], False)
        usual = s.ask(text, max=20)['text']
        self.assertNotIn('error', s.ask(text, max=20, **{'try': {'exact': 1}}))
        self.assertEqual(s.ask(text, max=20, **{'try': {'exact': 0}})['text'], usual)
        for kb, more in ((None, {}), (128, {'tile_kb': 128})):
            s.number += 1
            s.write({'id': s.number, 'text': 'Hello', 'max': 2, 'try': dict(more, debug=1)})
            tune = {}
            while True:
                d = s.line()
                if d.get('debug') == 'tune':
                    tune.update(d['v'])
                if d.get('done'):
                    break
            self.assertEqual((tune['tile_kb'], tune['prefetch']), (kb or 64, 1024))


if __name__ == '__main__':
    unittest.main(verbosity=2)
