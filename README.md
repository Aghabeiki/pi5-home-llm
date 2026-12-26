# Pi 5 Home LLM

A language model on a Raspberry Pi 5, as a Home Assistant app: Google's Gemma 4 E2B
with its own small engine in C and AArch64 assembly.

**Status: early.** Version 0.3 has a chat box, an optional OpenAI-style API and a
dashboard. **On one Raspberry Pi 5 (8 GB), version 0.2.2 wrote 10 to 13 words
(tokens) a second with Gemma 4 E2B (4-bit).**

## Models

You choose one on the dashboard. A model is downloaded only after you click.

| | Gemma 4 E2B (4-bit), default | Gemma 4 E2B Mobile (2/4-bit) |
|---|---|---|
| Setting `model` | `gemma-4-e2b` | `gemma-4-e2b-mobile` |
| Google's files | [4-bit version](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) | [mobile version](https://huggingface.co/google/gemma-4-E2B-it-qat-mobile-transformers) |
| Download | 3.4 GB | 2.5 GB |
| Size on the card, with the prepared file | 5.0 GB | 3.4 GB |
| RAM (the prepared file, mapped) | 1.6 GB | 0.9 GB |
| Home commands right, in our test of 15 | 15 | 15 |
| Licence of the model | Apache 2.0 | Apache 2.0 |

The Mobile version stores part of its numbers with 2 bits. On a PC it wrote
faster (20 against 13 words a second, without guesses), but its answers are weaker:
in a small test it translated "Thursday" with the wrong weekday, where the 4-bit
version was right. Its speed on the Pi is not measured yet. Both use the same engine
and the same small helper model
([source](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF)), which is counted in
the sizes above.

## What it cannot do yet

No images or sound, one request at a time. The API accepts tool calls, but control of a
home through Assist is **not tested with a real Home Assistant yet**.

## What was tested

Both models were tested a little with English, Dutch and Persian text, on a PC with
this engine. The ARM build ran in a processor emulator. Version 0.2.2 also ran on a
Raspberry Pi 5, with the 4-bit version.

- Home commands with a forced answer form: 15 of 15 right with both models, 5 in
  each language.
- 4-bit version: answers follow those of llama.cpp with the same model in 7 of 8
  test prompts, up to places where two choices were nearly equal.
- Mobile version: 309 of 323 words are the same as with Google's own code, when both
  continue the same text.

These are small tests. They do not show how good the answers are in general.

## Needs

- Raspberry Pi 5 with 8 GB and Home Assistant OS (64-bit)
- About 6 GB of free space (about 4.5 GB for the Mobile version alone)

## Install

1. In Home Assistant open the app store (formerly add-on store).
2. Open the menu, choose **Repositories** and add `https://github.com/Aghabeiki/pi5-home-llm`
3. Install **Pi 5 Home LLM**, start it and open it from the sidebar.

The app is built on your Pi at install time, which takes a few minutes.
See `small_moe/DOCS.md` for use, the API and settings.

## Layout

- `small_moe/app/` dashboard, API, download, memory rules (Python standard library only)
- `small_moe/engine/` the engine `sme`, its tokenizer and the Pi benchmark
- `tests/` tests

## Development

    python3 -m unittest discover -s tests
    DEV=1 DEMO=1 python3 small_moe/app/server.py   # http://127.0.0.1:8099 with made-up data

`DEV=1` listens on 127.0.0.1 only (dashboard 8099, API 8080). `DATA_DIR`, `PORT`,
`API_PORT`, `SME` and `PIBENCH` can be set. A word list can also be made by hand:

    python3 small_moe/app/wordlist.py model.gguf list.txt --scripts latin,cyrillic

The tokenizer and chat format tests compare with answers saved from llama.cpp in
`tests/data/`.

## How it is made

AI helped a lot in making this project, with the code and with the texts.

## Licence

MIT, see `LICENSE`. The models are downloaded separately, from the links above. They
are Google's and have the Apache 2.0 licence.
