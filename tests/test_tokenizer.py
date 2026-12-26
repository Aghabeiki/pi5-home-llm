"""The C tokenizer against llama.cpp, and round trips.

The answers of llama.cpp are saved in data/tokens.json. To make them again,
start llama-server with the Gemma 4 E2B GGUF and run:
    python3 tests/test_tokenizer.py --save http://127.0.0.1:8095
The test needs GEMMA_GGUF=<path of the GGUF> and a C compiler; without them it is skipped.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "small_moe", "engine")
REFS = os.path.join(HERE, "data", "tokens.json")
GGUF = os.environ.get("GEMMA_GGUF", "")     # the Gemma 4 E2B GGUF, not part of the repository

CLI = r"""
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "tokenizer.h"
/* cli pack GGUF OUT | cli run BLOCK SPECIAL  (stdin: "length\n" + bytes, repeated) */
int main(int argc, char **argv)
{
    if (argc > 3 && !strcmp(argv[1], "pack")) {
        FILE *f = fopen(argv[3], "wb");
        int rc = !f || fwrite("12345678", 1, 8, f) != 8 || tok_pack(argv[2], f);
        return (f && fclose(f)) || rc;
    }
    int fd = open(argv[2], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st))
        return 2;
    char *map = mmap(0, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    Tok *t = tok_open(map + 8); /* 8-byte aligned, not page aligned */
    if (map == MAP_FAILED || !t || tok_block_size(t) != (size_t)st.st_size - 8)
        return 2;
    static char text[1 << 20];
    static int ids[1 << 20];
    int n, special = atoi(argv[3]);
    while (scanf("%d", &n) == 1) {
        getchar();
        if (fread(text, 1, (size_t)n, stdin) != (size_t)n)
            return 3;
        text[n] = 0;
        int m = tok_encode(t, text, special, ids, 1 << 20);
        if (tok_encode(t, text, special, NULL, 0) != m)
            return 4;
        printf("%d", m);
        for (int i = 0; i < m; i++)
            printf(" %d", ids[i]);
        printf(" x");
        for (int i = 0; i < m; i++) {
            char piece[TOK_PIECE_MAX];
            int len = tok_decode(t, ids[i], piece);
            for (int k = 0; k < len; k++)
                printf("%02x", (unsigned char)piece[k]);
        }
        putchar('\n');
    }
    tok_close(t);
    return 0;
}
"""


def lines():
    """300 texts: languages, half-spaces, emoji, code, JSON, odd spacing."""
    en = ["Turn on the light in the kitchen.", "What is the temperature outside right now?",
          "The quick brown fox jumps over the lazy dog, doesn't it?", "I'd like to set a timer for 10 minutes and 30 seconds.",
          "Explain quantum entanglement to a 12-year-old.", "NASA's budget was $25.4 billion in 2023 (approx. 0.4%).",
          "email me at someone@example.com or visit https://example.org/a?b=1&c=2#d", "WHY IS EVERYTHING IN CAPITALS?!",
          "antidisestablishmentarianism and pneumonoultramicroscopicsilicovolcanoconiosis", "Well... yes -- no; maybe: \"perhaps\"."]
    nl = ["Doe het licht in de woonkamer uit.", "Hoe laat komt de vuilniswagen morgenochtend?",
          "Ik wil graag een kopje koffie, alsjeblieft.", "De kinderen spelen buiten in de tuin, ondanks de regen.",
          "Zet de verwarming op 19,5 graden.", "'s Ochtends eet ik een boterham met hagelslag.",
          "Geëerde heer, één ogenblik a.u.b.", "IJsselmeer, ijsje, zeeën, coördinatie, financiële",
          "Waarom heeft Nederland zoveel fietspaden?", "Arbeidsongeschiktheidsverzekeringsmaatschappij"]
    fa = ["چراغ آشپزخانه را روشن کن.", "امروز هوا چطور است؟", "می\u200cخواهم یک فنجان چای بنوشم.",
          "کتاب\u200cهای من روی میز هستند و نمی\u200cدانم کجا بگذارمشان.", "دمای اتاق را روی ۲۲ درجه تنظیم کن.",
          "ساعت ۱۲:۳۰ قرار ملاقات دارم؛ یادم بینداز.", "پایتخت ایران، تهران است.", "خانه\u200cها، ماشین\u200cها و درخت\u200cهای بزرگ‌تر",
          "«سلام» گفت و رفت…", "عربي: كيف حالك؟ يك ي ك"]
    emoji = ["I love pizza 🍕🍕🍕 and coffee ☕!", "👨‍👩‍👧‍👦 family 🇳🇱🇮🇷 flags 👍🏽", "✅ done ❌ failed ⚠️ careful",
             "→ ← ↑ ↓ ≤ ≥ ≠ ∞ √ π µ €", "🎉Party🎉time🎉"]
    code = ["def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
            "\tif (x != NULL && x->next) {\n\t\tfree(x);\n\t}\n", "for i in $(seq 1 10); do echo \"$i\"; done",
            "SELECT id, name FROM users WHERE age > 18 ORDER BY name DESC;", "<div class=\"a\">\n  <p>Hi &amp; bye</p>\n</div>",
            "std::vector<std::pair<int, int>> v{{1, 2}};", "```yaml\nservice: light.turn_on\ndata:\n  brightness: 255\n```"]
    js = ['{"name": "light.kitchen", "state": "on", "brightness": 128}', '[1, 2.5, -3e10, true, false, null]',
          '{\n  "a": {\n    "b": []\n  }\n}', '{"tool":"HassTurnOn","args":{"area":"woonkamer"}}', '{"متن": "سلام دنیا"}']
    odd = ["", " ", "  ", "   leading", "trailing   ", "a  b   c    d", "\n", "\n\n\n", "a\n\n\nb", " \n \n ", "\t\t\t",
           "x" + " " * 40 + "y", "\n" * 45, "a\r\nb\r\n", "\u00a0nbsp\u00a0here", "中文测试，日本語のテキスト、한국어", "Ünïcödé Ωμέγα Привет",
           "e\u0301 vs é", "\u200c\u200c", "▁already▁marked", "<0x41>", "1234567890123456789", "!!!!!!!!!!!!", "==========",
           "<bos>hello<eos>", "<|turn>user\nHi<turn|>\n<|turn>model\n", "<|channel>thought\n<channel|>", "<|tool_call>x<|\"|><tool_call|>",
           "<pad><unk><mask>", "< |turn> <turn|", "<<bos>>"]
    out = en + nl + fa + emoji + code + js + odd
    # Mixed lines up to 300.
    groups = [en, nl, fa, emoji, code, js, odd]
    seps = [" ", "\n", "", "  ", "\n\n", ", "]
    i = 0
    while len(out) < 300:
        a, b = groups[i % 7], groups[(i + 1 + i // 7) % 7]
        x, y = a[(i * 3 + 1) % len(a)], b[(i * 5 + 2) % len(b)]
        line = x + seps[i % 6] + (y.upper() if i % 11 == 0 else y)
        if i % 13 == 0:
            line = line[::-1].replace("\u0301", "")
        if line not in out:
            out.append(line)
        i += 1
    return out


def save(url):
    def ids(text):
        body = json.dumps({"content": text, "add_special": False, "parse_special": True}).encode()
        req = urllib.request.Request(url + "/tokenize", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)["tokens"]

    os.makedirs(os.path.dirname(REFS), exist_ok=True)
    with open(REFS, "w", encoding="utf-8") as f:
        json.dump([[t, ids(t) if t else []] for t in lines()], f, ensure_ascii=False, separators=(",", ":"))


@unittest.skipUnless(os.path.isfile(GGUF), "set GEMMA_GGUF to the Gemma 4 E2B GGUF to run this test")
@unittest.skipUnless(os.path.isfile(REFS) and shutil.which("gcc"), "needs the saved answers and gcc")
class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        src = os.path.join(cls.dir, "cli.c")
        with open(src, "w") as f:
            f.write(CLI)
        cls.cli = os.path.join(cls.dir, "cli")
        subprocess.run(["gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-D_GNU_SOURCE", "-I", ENGINE,
                        src, os.path.join(ENGINE, "tokenizer.c"), "-o", cls.cli], check=True)
        cls.block = os.path.join(cls.dir, "tok.bin")
        subprocess.run([cls.cli, "pack", GGUF, cls.block], check=True)
        with open(REFS, encoding="utf-8") as f:
            cls.refs = json.load(f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir)

    def encode(self, texts, special=1):
        data = b"".join(b"%d\n%s" % (len(t.encode()), t.encode()) for t in texts)
        out = subprocess.run([self.cli, "run", self.block, str(special)], input=data,
                             capture_output=True, check=True).stdout.decode().splitlines()
        result = []
        for line in out:
            head, _, piece = line.partition(" x")
            result.append(([int(v) for v in head.split()[1:]], bytes.fromhex(piece)))
        return result

    def test_equal_to_llama_cpp_and_round_trip(self):
        texts = [t for t, _ in self.refs]
        self.assertEqual(len(texts), 300)
        got = self.encode(texts)
        wrong = [t for (t, want), (ids, _) in zip(self.refs, got) if ids != want]
        print("\ntokenizer: %d of %d lines equal to llama.cpp" % (len(texts) - len(wrong), len(texts)))
        self.assertEqual(wrong, [])
        # A written U+2581 means a space to this tokenizer: it comes back as one.
        back = [t for t, (_, raw) in zip(texts, got) if raw.decode() != t.replace("\u2581", " ")
                and "<0x" not in t]
        self.assertEqual(back, [])

    def test_control_words_as_plain_text(self):
        (ids, raw), = self.encode(["<bos><turn|>"], special=0)
        self.assertNotIn(2, ids)
        self.assertNotIn(106, ids)
        self.assertEqual(raw, b"<bos><turn|>")

    def test_long_text(self):
        text = "Hallo wereld, سلام دنیا 🍕\n" * 4000
        (ids, raw), = self.encode([text])
        self.assertEqual(raw.decode(), text)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--save"]:
        save(sys.argv[2])
    else:
        unittest.main()
