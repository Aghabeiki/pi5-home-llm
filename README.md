# Pi 5 Home LLM

A language model on a Raspberry Pi 5, as a Home Assistant app: Google's Gemma 4 E2B
or E4B, or Ling 3.0 Tiny, with its own small engine in C and AArch64 assembly. To compare,
one more model runs with Google's LiteRT-LM engine.

**Status: early.** It has an optional OpenAI-style API and a page with a chat, the models,
what the Pi is doing and the settings.
**On one Raspberry Pi 5 (8 GB), version 0.4.0 wrote 18 to 20 words (tokens) a second
with Gemma 4 E2B (4-bit) in short chats, and 8 to 11 in a chat of 11,000 words.**

## Models

A model is downloaded only after you click. The page shows which one is in use and who
asked for it. **Use** takes another one, and a program can name any ready model in its
request, as with other model servers; `GET /v1/models` lists them all. The setting `model`
is the one used after a start of the app.

| | Gemma 4 E2B (4-bit), default | Gemma 4 E2B Mobile (2/4-bit) | Gemma 4 E4B (4-bit) |
|---|---|---|---|
| Setting `model` | `gemma-4-e2b` | `gemma-4-e2b-mobile` | `gemma-4-e4b` |
| Google's files | [4-bit version](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) | [mobile version](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers) | [4-bit version](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf) |
| Download | 3.4 GB | 2.5 GB | 5.2 GB |
| Size on the card, with the prepared file | 5.0 GB | 3.4 GB | about 8.3 GB |
| RAM (the prepared file, mapped) | 1.6 GB | 0.9 GB | about 3.1 GB |
| Home commands right, in our test of 15 | 15 | 15 | not measured |
| Licence of the model | Apache 2.0 | Apache 2.0 | Apache 2.0 |

**Ling 3.0 Tiny (4-bit)**, setting `model`: `ling-3-tiny`, is a second kind of model
([model page](https://huggingface.co/inclusionAI/Ling-3.0-tiny), MIT licence;
[files](https://huggingface.co/bartowski/Ling-3.0-tiny-GGUF)). It downloads 4.6 GB, and the
prepared file adds about 0.7 GB. It works well with tools without thinking (switch
thinking off for speed). It needs 3 GB of memory or more: of its many small parts
only the most used stay in memory, the others are read from the card while it works, so with
less memory it is slower. The setting **Memory for the model (MB)** sets how much it may use for them
(0 = automatic). It has no helper that guesses words, and word lists do not apply to it.
In our test of 48 home jobs (on a PC, with this engine) it did 42 right without thinking, and
wrote about 110 words for a job. On one Pi 5 (8 GB) it wrote about 10 words a second in short
chats and 7 in long ones, and read about 70 words a second.

**Which one?**

- **E2B**: the best start: small, and good with tools when it thinks first.
- **E2B Mobile**: the smallest.
- **E4B**: a little better still, about half as fast as E2B. It needs
  about 3.1 GB of memory and about 8.3 GB on the card, and about 9.2 GB free to
  download and prepare it. On one Pi it wrote about 10 words a second in short chats.

The Mobile version stores part of its numbers with 2 bits. On a PC it wrote
faster (20 against 13 words a second, without guesses), but its answers are weaker:
in a small test it translated "Thursday" with the wrong weekday, where the 4-bit
version was right. Its speed on the Pi is not measured yet.

All models can think before they answer. This is on by default; it makes them much better
with tools, and slower. Every model has its own switch for it.

**Gemma 4 E2B Mobile (Google engine)**, setting `model`: `gemma-4-e2b-google`, is Google's
Mobile model ([model page](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm), Apache 2.0 licence) run by
Google's own engine, LiteRT-LM, instead of the app's engine. It is optional: take it to compare
the two on your Pi. It downloads 2.5 GB, and the prepared cache adds about 0.8 GB. It needs more
memory than the Mobile version above, more the longer the chat, and in our tests on a PC it was
slower in long chats. Its speed is not measured on a Raspberry Pi yet. See
`small_moe/DOCS.md`
for what that engine does not have.

All other models use the app's own engine. Each Gemma model in the table uses a small helper model,
counted in the sizes above: the two E2B models share one
([source](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF)), E4B has its own
([source](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)).

## What it cannot do yet

No images or sound, one request at a time. The API accepts tool calls, but control of a
home through Assist is **not tested with a real Home Assistant yet**.

## What was tested

The two E2B models were tested a little with English, Dutch and Persian text, on a PC with
this engine. The ARM build ran in a processor emulator. Version 0.4.0 also ran on a
Raspberry Pi 5, with E2B (4-bit) and E4B, and version 0.5.0 with Ling 3.0 Tiny.

- 48 home jobs with a long system text and 19 tools, in a pretend home, with the same 4-bit
  models in llama.cpp: E2B 43 right with thinking and 12 without, E4B 46 and 31.
  Ling 3.0 Tiny, without thinking: 42 with this engine, 40 to 41 with llama.cpp.
- Home commands with a forced answer form: 15 of 15 right with both E2B models, 5 in
  each language.
- 4-bit version: answers follow those of llama.cpp with the same model in 7 of 8
  test prompts, up to places where two choices were nearly equal.
- Mobile version: 309 of 323 words are the same as with Google's own code, when both
  continue the same text.

These are small tests. They do not show how good the answers are in general.

## Needs

- Raspberry Pi 5 with 8 GB and Home Assistant OS (64-bit)
- About 6 GB of free space with the default model (about 4.5 GB for the Mobile version alone,
  about 9.2 GB for E4B alone, about 6.2 GB for Ling alone)

## Install

1. In Home Assistant open the app store (formerly add-on store).
2. Open the menu, choose **Repositories** and add `https://github.com/Aghabeiki/pi5-home-llm`
3. Install **Pi 5 Home LLM**, start it and open it from the sidebar.

The app is built on your Pi at install time, which takes a few minutes.
See `small_moe/DOCS.md` for use, the API and settings.

## Layout

- `small_moe/app/` dashboard, API, download, memory rules (Python standard library only), and
  `google_run.py`, which runs Google's engine
- `small_moe/engine/` the engine `sme`, its tokenizer and the Pi benchmark. `sample.txt` is a short
  chat in many languages that Gemma reads once while it is prepared: from it the engine learns how to
  find the few hundred likely words quickly, without scoring all 262,144.
- `tests/` tests of the app, the page and the engine

## Development

    python3 -m unittest discover -s tests          # needs gcc for the engine's tests
    CHROME=chrome-headless-shell python3 tests/test_page.py
    python3 tests/check_gemma.py --sme sme --model gemma.sme
    DEV=1 DEMO=1 python3 small_moe/app/server.py   # http://127.0.0.1:8099 with made-up data

`DEV=1` listens on 127.0.0.1 only (dashboard 8099, API 8080). `DATA_DIR`, `PORT`,
`API_PORT`, `SME` and `PIBENCH` can be set. A word list can also be made by hand:

    python3 small_moe/app/wordlist.py model.gguf list.txt --scripts latin,cyrillic

The tokenizer and chat format tests compare with answers saved from llama.cpp in
`tests/data/`.

## How it is made

AI helped a lot in making this project, with the code and with the texts.

## Licence

MIT, see `LICENSE`. The models are downloaded separately, from the links above. The Gemma
models are Google's and have the Apache 2.0 licence; Ling 3.0 Tiny has the MIT licence.
Google's engine, the package `litert-lm-api`, has the Apache 2.0 licence. It is not in this
repository: it is fetched from [PyPI](https://pypi.org/project/litert-lm-api/) while the app is
built.
