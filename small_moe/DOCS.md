# Pi 5 Home LLM

An early version. It runs a language model (Gemma 4 E2B or E4B, or Ling 3.0 Tiny) with
its own small engine; one more model runs with Google's engine, to compare. **On one
Raspberry Pi 5 (8 GB), version 0.4.0 wrote 18 to 20 words (tokens) a second with E2B in short
chats.** How good its answers are is only tested a little.

## First start

1. Open the app from the sidebar.
2. On the **Models** page, press **Download** next to a model (**Show all** lists them). For
   the default model it fetches two files from Hugging Face, about 3.4 GB in all.
   It never starts by itself. A stopped download goes on where it was, and both
   files are checked after the download.
3. The app then prepares the model once. This writes one more file of about 1.6 GB.
4. When the top of the page says **Ready**, type your question on the **Chat** page.

You need about 6 GB of free space for the default model (see Models for the others). The
model files are not part of Home Assistant backups.

The page has four parts: **Chat**, **Models**, **Activity** (memory, requests, the last
hour and the cost) and **Settings**. A note at the top about a model that did not start can be
closed.

## Models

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
thinking off for speed: see Thinking). It needs 3 GB of memory or more: of its many small parts
only the most used stay in memory, the others are read from the card while it works, so with
less memory it is slower. **Memory for the model (MB)** sets how much it may use for them
(0 = automatic). It has no helper that guesses words, and word lists do not apply to it.
In our test of 48 home jobs (on a PC, with this engine) it did 42 right without thinking, and
wrote about 110 words for a job. On one Pi 5 (8 GB) it wrote about 10 words a second in short
chats and 7 in long ones, and read about 70 words a second.

**Which one?**

- **E2B**: the best start: small, and good with tools when it thinks first.
- **E2B Mobile**: the smallest.
- **E4B**: a little better than E2B, about half as fast. It needs
  about 3.1 GB of memory and about 8.3 GB on the card, and about 9.2 GB free to
  download and prepare it. On one Pi it wrote about 10 words a second in short chats.

The Mobile version stores part of its numbers with 2 bits. On a PC it wrote
faster (20 against 13 words a second, without guesses), but its answers are weaker:
in a small test it translated "Thursday" with the wrong weekday, where the 4-bit
version was right. Its speed on the Pi is not measured yet.

**Gemma 4 E2B Mobile (Google engine)**, setting `model`: `gemma-4-e2b-google`, is Google's
Mobile model ([model page](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm), Apache 2.0 licence) run by
Google's own engine, LiteRT-LM, instead of the app's engine. It is optional: take it to compare
the two on your Pi. It downloads 2.5 GB, and the prepared cache adds about 0.8 GB. It needs more
memory than the Mobile version above, more the longer the chat, and in our tests on a PC it was
slower in long chats. Its speed is not measured on a Raspberry Pi yet. See
[What Google's engine does not have](#what-googles-engine-does-not-have).

All other models use the app's own engine. Each Gemma model in the table uses a small helper model
that guesses words, counted in the sizes above: the two E2B models share one
([source](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF)), E4B has its own
([source](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)).

If the memory of the Pi looks too small for a model with the chosen chat length and
**Memory left free**, the page says so. You can still choose it.

### In use and start model

- **Model in use:** the one that answers now. It is always one that is on the card and
  prepared. The page names it, and says who asked for it and when.
- **Start model:** the setting `model`. It is used after a start of the app. If it is not
  ready then, the app takes the last one used, else any ready one.

The model in use changes only when

- you press **Use** on the Models page or choose it below the chat (this also makes it the
  start model),
- a program's request names another ready model (the start model stays),
- you delete it, or it cannot start. Then the start model takes over if it is ready, else
  another ready one. A model that fails three times in a row right after a change is left
  for the one before, and the page says why.

A finished download does not change the model in use, unless no model was ready.

### The Models page

The model in use is at the top, with its speeds, the memory and room it takes and the longest
chat. Below are the others that are being downloaded or have a problem; **Show all** opens the
whole list. Only the buttons that apply are there:

- **Download**, **Stop**, **Go on**: one download at a time. A download changes nothing
  about which model answers. The app then prepares the model; **Prepare again** appears
  if that failed.
- **Use**: takes the model at once.
- **Delete**: asks first and says how much space it frees. It also works for the model in
  use: the engine is stopped first, and an answer that was running ends with an error. A
  helper stays as long as another model on the card uses it.

The option `model` on the configuration page sets the start model. It never downloads
anything.

With the app's own engine, core settings work with every model and word lists with the Gemma
models. The kept tool list is one per model, so switching back and forth does not read it
again. The request list, the log and the cost note which model answered; speeds and the price per word of a model use only its
own answers.

## Chat

The chat stays in the browser tab until you press **New chat** or close the tab. The model
that answers is chosen below the question. **Stop**, or closing the page, stops the answer;
looking at another of the four parts does not.

**Think first** counts for this chat only and is kept with it. A new chat starts with the switch of
the model (see Thinking).

The chat has no tools: it cannot switch lights or read your devices.

## Thinking

The model can think before it answers: it first writes down its thoughts, then the
answer or the tool call. In our test of 48 home jobs with a long system text and 19
tools (on a PC), E2B did 43 right with thinking and 12 without, E4B 46 and 31. The
price is time: about 600 words of thoughts for a job, written before the answer
starts. It is on by default, and every model has its own switch. For quick voice commands
it may be better off.

- **What the program says wins.** For one API request the app reads `reasoning_effort`
  (`"none"` or `"minimal"`: off; `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`: on),
  `reasoning.effort` (the same words), `reasoning.enabled` and
  `chat_template_kwargs.enable_thinking` (true or false). With the
  Gemma models a request that switches it starts differently, so the system text and tools
  are read again.
- **Else the switch of the model counts**: **Think first** under **Models**. It counts at once, for
  programs that say nothing about thinking and for new chats on the page. Many programs send
  nothing when thinking is switched off in them: then switch it off here, too, and the program
  decides.
- **The model list of the API** (`/v1/models`) says for every model that thinking can be switched
  and how its switch stands: `reasoning`, in the form OpenRouter uses.

The request list on the page and the `answer` line of the log say for every answer whether
thinking was on and who decided: `on, asked`, `off, asked`, `on, setting` or `off, setting`.

The API gives the thoughts apart from the answer, as `reasoning_content` (in a
stream `delta.reasoning_content`); `"include_reasoning": false` leaves them out.
`usage.completion_tokens_details.reasoning_tokens` counts them. They count towards
`max_tokens`; without one the limit is 4096 words with thinking, 1024 without,
and never more than the context leaves. A thought has no limit of its own. If the
limit is reached inside a thought, the answer is empty with `finish_reason`
`length`.

A program with tools should send the `reasoning_content` of a tool-calling answer
back with that message, so that less has to be read again.

An answer held to a form (`json_schema`, `tool_choice` `required` or one function)
is written without thoughts. In the chat the thoughts are folded above the
answer and are not sent back with the next question.

## API

The app sends the model exactly what your program sent, in the model's own chat
format, and changes nothing in its answers, except for the short answer after a
home command (see below), which you can switch off.

Off by default. To use it, open the app's **Configuration** page, and under
**Network** give port 8080 a number.

- `POST /v1/chat/completions`, with or without `stream`
- `GET /v1/models` and `GET /v1/models/NAME`: every model that is ready, each with the
  context (the setting, at most what the model can take), the longest advised answer (a
  quarter of the context) and the price of a word (if you filled one in and the model's
  speed was measured, see Cost). `"status": {"value": "loaded"}` marks the one in use,
  `"unloaded"` the others, as llama.cpp's server does. The OpenAI API has no fields for
  these; the other names are those of OpenRouter and vLLM, and not every program reads them.
- The field `model`: leave it out (or empty) to get the model in use. The name of another
  ready model (the setting values above, such as `gemma-4-e4b`) makes that one answer: the
  app switches to it when the request's turn comes, which takes a while (the engine starts
  again). Any other name is refused with 404 and `model_not_found`. The answer's `model`
  says which one really answered.
- `tools` and `tool_choice` (`auto`, `none`, `required`, one function): the answer
  has `tool_calls`; send the result back as a `tool` message.
- `response_format` with `json_schema` for a simple object.
- `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed` (a whole
  number for the random choices) and `stop` (up to 4 texts; they end the answer, not a
  thought).
- Refused: the old `functions` field, and `n` other than 1.
- Accepted but without effect: `parallel_tool_calls`, `frequency_penalty`,
  `presence_penalty`, `logprobs` and `reasoning.exclude`.

A request may be up to 4 MB, also sent in pieces (chunked). Up to 4 requests are taken at a
time, the one being answered included; a fifth is refused with 503. While a stream has
nothing to say, it sends the comment line `: wait` every 15 seconds. A chat that does not fit
the context is refused with 400 and `context_length_exceeded` (in a stream, an error event
with that code).

The engine can be held to a form for these fields: text, a fixed value or a list of
values, whole numbers (up to 10^12 where the schema sets no limit), numbers with one
decimal, yes/no, a list of up to 4 of the allowed values, a list with exactly one free
entry, a choice between such forms (`anyOf`), and any of these or `null`. Every optional
field may be left out. Objects inside objects are not supported. A text is as long as
the model makes it, or at most `maxLength` letters; if the answer reaches its limit, it
ends with `finish_reason` `length`. `minLength`, `multipleOf`, `format` and the
exclusive limits are not checked. With `required`, one function or `json_schema` a
schema outside this is refused with an error. A text in a forced tool call cannot hold
the model's own marks (like `</arg_value>`).

With Google's engine there are no forms: see
[What Google's engine does not have](#what-googles-engine-does-not-have).

A form makes the answer fit the schema. It does not make it right: if the model
wants a value that is not allowed, it has to pick another one.

The app never adds words of its own. If the model writes nothing after a tool (or only
thoughts), the answer is empty, and your program gets it that way.

With `auto` the model writes freely, so it can answer in plain text. A tool call
that can be read is handed to your program exactly as the model wrote it, also if
it does not fit the tool's schema or names a tool that is not in the list; your
program should answer with the error, so that the model can go on. A call that
cannot be read stays in the answer as text. Without `temperature` a request gets
1.0, the value of the model's maker.

**The tool list is kept** (not with Google's engine). After a request with tools, the app
saves what the model read of the system text and the tools to one file (about 42 MB for Home
Assistant's list), and loads it instead of reading it all again. There is one such file per model. It is written at
most once in 30 minutes, holds no chat, is left out of backups and is deleted with
its model. The option **Keep the tool list** (`keep_tool_list`) turns it off.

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

### What Google's engine does not have

With **Gemma 4 E2B Mobile (Google engine)**:

- `tool_choice` `required` or one function, and `json_schema`, are refused with error 400:
  its answers cannot be held to a form. `auto` and `none` work as with the other models.
- no core settings and no **Find the fastest**: it uses up to 4 cores.
- no word lists.
- no kept tool list: after a start of the app the tools are read again.
- no helper that guesses words.
- chats of at most 32768 words.

Tools, thinking, stop texts and the two chats in memory work as with the other models. The
length of chat it has ready grows with the chat, up to **Longest chat**. When it grows, what was
read before is read again, so that one answer waits longer.

## Use it with Home Assistant Assist

**Not tested with a real Home Assistant yet.**

Assist needs a conversation integration that lets you set the address of an
OpenAI-style server. Give it:

- Address: `http://HOSTNAME:8080/v1`. HOSTNAME is the internal name of this app;
  the page shows the whole address under **Settings**, **Programs**, and the app's info page
  shows the name.
  No port needs to be published for this.
- Model: a ready model, for example `gemma-4-e2b`. The app switches to it when needed, so
  two programs that name different models make it start the engine again each time they
  take turns.
- Key: none. If the integration insists on one, type anything.

Then choose that agent in your voice assistant's settings and allow it to control
devices there. Expose only the devices you want it to control: a small model can
pick the wrong one. Integrations that send the old `functions` field do not work.

## Settings

Every change on the **Settings** page is saved at once.

| Setting | Default | Meaning |
|---|---|---|
| Start model (`model`) | Gemma 4 E2B (4-bit) | Used after a start of the app. On the page: **Use**. See Models. |
| Give memory back after (Quiet after) | 10 minutes | Without requests for this long, the model's memory is given back, but only if memory is short (see below). |
| Memory left free | 700 MB | Below this, the model's memory is given back between requests. |
| Memory for the model (MB) | 0 (automatic) | Only for Ling 3.0 Tiny: memory for its parts, up to 7000. More = faster, less = more room for other apps. It is lowered when memory gets short. |
| Cores for reading | Auto | 1 to 4, or Auto (all). Fewer leaves cores to Home Assistant. |
| Cores for writing | Auto | 1 to 4, or Auto: the engine chooses by measuring. More is not always faster. |
| Longest chat | 8192 words | The context window: question, chat so far and answer together. A list from 2048 up to what the model can take (131072; 32768 with Google's engine). See below. |
| Debug log | off | Numbers about speed and memory on the log page, for 24 hours. |
| Price of 1 kWh | 0 | For the cost, 0 to 5. 0 = not filled in. |
| Extra power while the model works | 5 W | For the cost, 0 to 50: what the Pi draws more while the model works. |
| Price of the Pi | 0 | For the cost, 0 to 5000: with card and power supply. |
| Years it should last | 5 | For the cost, 0.5 to 30. |
| Currency | € | 1 to 3 letters or currency signs, no dot or space. Only shown. |
| Keep the tool list | on | Saves the read tool list to the card. Configuration page only. |

You can change them on the app's configuration page or on the Settings page. For each setting
the latest change counts: changing one on the configuration page leaves the others as you set
them on the page. A change on the configuration page counts after the next start of the app.

Reading the model from the card takes about 20 seconds on a Pi 5, so the app keeps
it in memory when it can. It is loaded right after the app starts, if that still
leaves the reserve free. After the idle time it is given back only if the free room
without it is less than twice **Memory left free**. When memory runs low it is
given back at once. The next request after that has to load the model again,
which takes longer. Clicking into the question box already starts the loading.

### Longest chat

| Words | Memory for full chats, E2B and E2B Mobile | E4B | Ling |
|---|---|---|---|
| 8192 | about 110 MB | about 300 MB | about 180 MB |
| 32768 | about 250 MB | about 630 MB | about 270 MB |
| 131072 | about 800 MB | about 1.9 GB | about 620 MB |

The engine takes the memory as the chat grows, not at once. The real limit is time: a
Pi 5 reads about 140 words a second with E2B (4-bit), so a new text of 8000 words takes about a minute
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

The Activity page shows it per million words read and written (from the speed of
your last answers; reading only from answers with at least 50 new words), for
the last answer, and for everything since a date. **Start from zero**
starts that count again. A changed price counts for everything since that date.

The API names the price of one word in its model list (`pricing`) and the cost
of an answer in `usage.cost`, both only after you filled in a price. `pricing` appears for
a model once its speed was measured here: it needs an answer that read at least 50 new
words. Programs usually show these numbers as dollars; nothing is converted.

## Cores

With the app's own engine, the number of cores for reading and for writing acts at once,
without starting the engine again. **Find the fastest** (Settings, **Start**) reads and writes a short text
with 1 to 4 cores (writing also with Auto), twice each, and shows words a second.
It takes up to about 3 minutes, loading the model included, does not start while an
answer runs, and a question stops it. Nothing changes until you press the button under
the result. Other apps and heat change the numbers, so two tests can differ.

## Debug log

A switch under Settings, **Checks** (and the option `debug_log`), off by default, acts at
once. It writes many numbers about every answer to the app's log page: times,
cores, processor speed, heat, memory and reading from the card. Never any text of
a chat, tool names or device names. It turns itself off after 24 hours, because
the log is written to the SD card. To turn it on again after that, use the switch
under Settings.

## Word list

The model knows 262,144 words (word pieces). A list limits which of them it may
write. It is **not needed for speed**: the engine picks the likely words with a
small sketch first. It stays as an option, and its effect on the answers is not
checked, so "All words" is the default.

Word lists are for the Gemma models with the app's own engine. To build one, tick the
writing systems you want under Settings, **Word list**, **Build a list**, and press **Build and use**. The page
offers those found in the model's own words, with the number of words of each
(the app reads the table once, in the background). Digits, signs, emoji, plain
A–Z, special and byte words always stay. You can add your own words, or put a
text file with one word number per line in `/data/wordlists`. Lists made by an
earlier version stay and can still be used.

## Words on the page

- **Word**: a piece of a word, as the model counts them.
- **Layer**: one of the model's steps (35 in E2B, 42 in E4B, 24 in Ling). Activity,
  **Layers of the model**, shows which are in memory.
- **On the card**: not in memory; it is read again from the SD card or disk.
- **Free** memory: what other apps can take without the model giving anything back.
- **Known** (in the list of requests): words that were still in memory and not read again.
- **Good guesses**: the helper model guesses the next words; right guesses save time.
- **Reading, Writing**: words a second, averaged over the last answers of this Pi.

## Test my Pi

Under Settings, **Checks**. It measures memory, processor and card speed, takes about a
minute and uses up to 300 MB of memory.

## For developers

The slug `small_moe` and its folder keep their names: changing them would delete the
settings and models of installed copies.
