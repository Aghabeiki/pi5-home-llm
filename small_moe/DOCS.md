# Pi 5 Home LLM, version 0.3

An early version. It runs a language model (Gemma 4 E2B) with
its own small engine. **On one Raspberry Pi 5 (8 GB), version 0.2.2 wrote 10 to 13 words (tokens) a second.** How good its answers
are is not measured yet.

## First start

1. Open the app from the sidebar.
2. Press **Download**. It fetches two files from Hugging Face, about 3.4 GB in all.
   It never starts by itself. A stopped download goes on where it was, and both
   files are checked after the download.
3. The app then prepares the model once. This writes one more file of about 1.6 GB.
4. When **Engine** says Ready, type in the chat box.

You need about 6 GB of free space. **Delete all** removes every model file. They
are not part of Home Assistant backups.

## Models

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

Choose one under **Model** on the dashboard. If its files are not on the card, the
page says how much it will download and how much space the card has, and starts
only after your click. The present model keeps answering until the new one is
downloaded and prepared; then the engine starts again with it. If the download or
the preparing fails, the present model stays and the error is shown. If the engine
cannot start three times in a row with the new model, the app goes back to the one
before and says why.

**Remove from the card** deletes the files of a model that is not in use. It asks
first and says how much space it frees. The helper stays.

The option `model` on the configuration page sets the same choice. It never starts
a download; the dashboard asks for your click.

Word lists and core settings work with every model. The kept tool list belongs to
one model and is read again after a change. The API name stays `gemma-4-e2b`,
whichever model is in use. The request list, the log and the cost note which model
answered; speeds and the price per word use only the answers of the model in use.

## Chat box

The chat lives in your browser only and is gone when you leave the page. One
request runs at a time. **Stop**, or closing the page, stops the answer.

The chat box has no tools: it cannot switch lights or read your devices.

## API

Off by default. To use it, open the app's **Configuration** page, and under
**Network** give port 8080 a number.

- `POST /v1/chat/completions`, with or without `stream`
- `GET /v1/models` and `GET /v1/models/gemma-4-e2b`, with the context, the longest
  advised answer (a quarter of the context) and the price of a word (if you filled
  one in, see Cost). The OpenAI API has no fields for these; the names are those of
  OpenRouter and vLLM, and not every program reads them.
- `tools` and `tool_choice` (`auto`, `none`, `required`, one function): the answer
  has `tool_calls`; send the result back as a `tool` message.
- `response_format` with `json_schema` for a simple object.

The engine can be held to a form for these fields: text, a fixed value or a list of
values, whole numbers, numbers with one decimal, yes/no, a list of up to 4 of the
allowed values, a list with exactly one free entry, and a choice between such forms
(`anyOf`). Every optional field may be left out. Objects inside objects are not
supported. With `required`, one function or `json_schema` a schema outside this is
refused with an error.

A form makes the answer fit the schema. It does not make it right: if the model
wants a value that is not allowed, it has to pick another one.

After an action that worked, the model often answers with no text at all. After a
question (a state, a value) or a failed action it answers in words. So that a voice
assistant is not silent, the **app** then answers with a fixed text, "Done." as it
comes. This text comes from the app, not from the model. Change it with the setting
**Short answer after a home command** (`short_answer`), for example into your own
language. Leave it empty to get only what the model writes. It is never used when
the result of the action has an error in it.

With `auto` the model writes freely, so it can answer in plain text. If a tool call
does not fit the tool's schema, the app first removes wrong entries from optional
lists such as `domain` or `device_class` (only if the call does not then reach more
devices). If that is not enough, the model is asked once more for the same tool,
held to the form. Tools outside the simple kind are not held to a form.

Behind a long system text the model tends to write about a tool instead of calling
it. When the system text and the tools have 12,000 letters or more, the app adds one
line to the end of each user message: "Use a tool if one fits."

**The tool list is kept.** After a request with tools, the app saves what the model
read of the system text and the tools to one file (about 42 MB for Home
Assistant's list), and loads it instead of reading it all again. It is written at
most once in 30 minutes, holds no chat, is left out of backups and is deleted with
the model. The option **Keep the tool list** (`keep_tool_list`) turns it off.

**Two chats stay in memory.** A request that goes on with one of the last two chats
reads only what is new. A third one takes the place of the shorter chat.

A long list of tools makes a long request: about 40 tools are about 4000 word
pieces that the model has to read. The first request after a change is slow.

There is **no key**: everyone who can reach that port can use the model. Only open it
in a network you trust, never to the internet. Other apps on the same Pi can reach
it over Home Assistant's internal network even when no port is set.
Requests must have `Content-Type: application/json`. Only text messages; no images
or sound. Special words of the model written inside a message (such as
`<turn|>`) work as special words.

## Use it with Home Assistant Assist

**Not tested with a real Home Assistant yet.**

Assist needs a conversation integration that lets you set the address of an
OpenAI-style server. Give it:

- Address: `http://HOSTNAME:8080/v1`. HOSTNAME is the internal name of this app;
  the dashboard shows the whole address, and the app's info page shows the name.
  No port needs to be published for this.
- Model: `gemma-4-e2b`
- Key: none. If the integration insists on one, type anything.

Then choose that agent in your voice assistant's settings and allow it to control
devices there. Expose only the devices you want it to control: a small model can
pick the wrong one. Integrations that send the old `functions` field do not work.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| Model | Gemma 4 E2B (4-bit) | See Models. |
| Short answer after a home command | Done. | Used when the model writes nothing after an action that worked. Empty = none. |
| Quiet after | 10 minutes | Without requests for this long, the model's memory is given back, but only if memory is short (see below). |
| Memory left free | 700 MB | Below this, the model's memory is given back between requests. |
| Cores for reading | Auto | 1 to 4, or Auto (all). Fewer leaves cores to Home Assistant. |
| Cores for writing | Auto | 1 to 4, or Auto: the engine chooses by measuring. More is not always faster. |
| Longest chat | 8192 words | The context window: question, chat so far and answer together. A list from 2048 up to what the model can take (131072). See below. |
| Debug log | off | Numbers about speed and memory on the log page, for 24 hours. |
| Price of 1 kWh | 0 | For the cost, 0 to 5. 0 = not filled in. |
| Extra watts | 5 | For the cost, 0 to 50: what the Pi draws more while the model works. |
| Price of the Pi | 0 | For the cost, 0 to 5000: with card and power supply. |
| Years it should last | 5 | For the cost, 0.5 to 30. |
| Currency | € | Up to 3 letters or a sign. Only shown. |
| Keep the tool list | on | Saves the read tool list to the card. Configuration page only. |

You can change them on the app's configuration page or on the dashboard; the latest
change counts.

Reading the model from the card takes about 20 seconds on a Pi 5, so the app keeps
it in memory when it can. It is loaded right after the app starts, if that still
leaves the reserve free. After the idle time it is given back only if the free room
without it is less than twice **Memory left free**. When memory runs low it is
given back at once. The next request after **Quiet** has to load the model again,
which takes longer. Clicking into the chat box already starts the loading.

### Longest chat

| Words | Memory for a full chat |
|---|---|
| 8192 | about 70 MB |
| 32768 | about 210 MB |
| 131072 | about 770 MB |

The engine takes the memory as the chat grows, not at once. The real limit is time: a
Pi 5 reads about 140 words a second, so a new text of 8000 words takes about a minute
and one of 30000 at least four. In a running chat only the new part is read. A change
starts the engine again.

## Cost

The cost is the time the engine works, times electricity plus wear. Fill in the
price of 1 kWh, the price of your Pi, or both.

- Electricity: the extra watts while the model works, times the price of 1 kWh.
  5 watts is a guess. A smart plug tells you: watts while it answers minus watts
  at rest. The Pi at rest is not counted, it runs for Home Assistant anyway.
- Wear: the price of the Pi, spread over the years it should last. It is counted
  only for the seconds of work.

The dashboard shows it per million words read and written (from the speed of
your last answers; reading only from answers with at least 50 new words), for
the last answer, and for everything since a date. **Start again from zero**
starts that count again. A changed price counts for everything since that date.

The API names the price of one word in its model list (`pricing`) and the cost
of an answer in `usage.cost`, both only after you filled in a price. Until the model
in use has answers to measure, a usual speed is taken (140 words a second reading,
10 writing). Programs usually show these numbers as dollars; nothing is converted.

## Cores

The number of cores for reading and for writing acts at once, without starting the
engine again. **Find the fastest** on the dashboard reads and writes a short text
with 1 to 4 cores (writing also with Auto), twice each, and shows words a second.
It takes up to 90 seconds, does not start while an answer runs, and a question
stops it. Nothing changes until you press **Use these**. Other apps and heat change
the numbers, so two tests can differ.

## Debug log

A switch on the dashboard (and the option `debug_log`), off by default, acts at
once. It writes many numbers about every answer to the app's log page: times,
cores, processor speed, heat, memory and reading from the card. Never any text of
a chat, tool names or device names. It turns itself off after 24 hours, because
the log is written to the SD card. To turn it on again after that, use the switch
on the dashboard.

## Word list

The model knows 262,144 words (word pieces). A list limits which of them it may
write. It is **not needed for speed**: the engine picks the likely words with a
small sketch first. It stays as an option, and its effect on the answers is not
checked, so "All words" is the default.

To build one, tick the writing systems you want under **Build a list**. The page
offers those found in the model's own words, with the number of words of each
(the app reads the table once, in the background). Digits, signs, emoji, plain
A–Z, special and byte words always stay. You can add your own words, or put a
text file with one word number per line in `/data/wordlists`. Lists made by an
earlier version stay and can still be used.

## Words on the dashboard

- **Word**: a piece of a word, as the model counts them.
- **Layer**: one of the model's 35 steps; the map shows which are in RAM.
- **On the card**: not in memory; it is read again from the SD card or disk.
- **Free room**: memory that other apps can take without the model giving anything back.
- **Guesses right**: the helper model guesses the next words; right guesses save time.
- **Reading, Writing**: words a second, averaged over the last answers of this Pi.

## Test my Pi

Measures memory, processor and card speed. It takes about a minute and uses up to
300 MB of memory.

## For developers

The slug `small_moe` and its folder keep their names: changing them would delete the
settings and models of installed copies.
