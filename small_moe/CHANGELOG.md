# Changelog

## 0.9.0

- A second engine to compare: **Gemma 4 E2B Mobile (Google engine)**, Google's Mobile model run
  by Google's LiteRT-LM (Apache 2.0). It is optional, and the other models work as before. It
  needs more memory than the app's own engine and was slower in long chats on a PC; its speed is
  not measured on a Raspberry Pi yet. It has no forced answer forms (`required`,
  `json_schema`), core settings, word lists or kept tool list.
- The app is built on Debian now instead of Alpine, because Google's engine needs it. While the
  app is built, the engine's package is fetched from PyPI. The next update takes longer to build.

## 0.8.1

- The app no longer writes "Done." when the model answers nothing, and the setting for it is gone.
  You now see that the answer is empty instead of a text the model never wrote.
- With thinking off, Gemma now also reads its earlier thoughts before tool calls again, as in llama.cpp.

## 0.8.0

- Every model has its own **Think first** switch, in the list under **Models**. For example, Ling can
  answer without thinking while E2B thinks first.
- The one switch for all models is gone, on the page and on the configuration page. If it was off on
  the page, all models start with thinking off. If you switched it off only on the configuration
  page, switch it off once more for each model.
- The model list of the API says that thinking can be switched, in the form OpenRouter uses. Programs
  that know this form can offer the choice. `reasoning_effort` also takes `"max"` (on).

## 0.7.1

- No binary files in the repository any more. The engine had three small number tables
  (`basis*.bin`) that nobody could read or check. Now your Pi works them out itself while it
  prepares a model: Gemma reads a short sample text (`engine/sample.txt`) once, for Ling its word
  list is enough. Models that are prepared already stay as they are.
- Gemma: twice as many words are looked at exactly before one is chosen, so fewer rare words are
  missed. It costs well under 1 % of the speed.

## 0.7.0

A version for quality: every part was reviewed and tested again.

- **New page** with four parts: Chat, Models, Activity and Settings. It fits a phone, follows
  light and dark, and shows tables, lists and right-to-left text in answers. The chat stays in
  the browser tab, and **Think first** is a switch of each chat. Settings are saved at once.
  While a long text is read, the page shows how far it is.
- **Gemma 4 E2B Mobile works.** In all earlier versions, preparing it failed after the download.
- Settings: a change on the configuration page no longer takes back the other settings that you
  made on the dashboard. For each setting the latest change counts.
- Ling: after a start its parts were counted as "not loaded", so they were given back after 10
  minutes and the next question was slow. Corrected. When other apps take memory while it rests, it
  now loads only what still fits. Long texts are read with fewer reads from the card.
- Gemma: two chats with the same system text or tools no longer push each other out of memory.
- Tool calls that a program asks for (`required`, one function) and `json_schema`: a text is no longer
  cut after 32 words, quotes and backslashes arrive as they are, lists arrive as lists, and Ling's
  calls no longer come out garbled. Whole numbers go up to 10^12; fields that may be `null` work.
- Tools whose description has a free object or `"required": null` are accepted.
- API: a chat that is too long gives error 400 with `context_length_exceeded` (was 500). `seed`
  works, `top_p: 0` takes the surest word, `stop` texts do not count inside thoughts. A slow stream
  sends a comment line every 15 seconds, so that programs do not give up. Requests of programs
  that have left no longer block the queue.
- Reading a very long text for more than 30 minutes is no longer stopped.
- After a crash, the waiting requests are answered by the new start instead of failing, too.
- The memory needed for long chats was shown too low; the engine keeps two chats.
- On a processor without the needed instructions (a Pi 4, for example) the app says so.

## 0.6.0

- New model list. The page shows the model in use, since when, and who asked for it: you, a
  program or the start setting. **All models** opens the rest, each with its own Download,
  Use and Delete. The model in use can be deleted, too.
- A program can switch the model: the API lists every model that is ready, and a request
  uses the one it names. Before, any name was accepted. Now a name that is not ready gets
  error 404, and a program that still sends an old name may switch the model. Look at the
  model set in your programs.
- A shorter page: settings, cost, charts and tests are folded until you open them.
- Thinking: the setting is now called **Think when the program does not say**, because some
  programs send nothing when you switch thinking off in them. It is next to the model now and
  counts at once; before, a change was lost without **Save**. The request list shows if a
  model was thinking, and who decided.
- Ling: switching thinking on or off no longer reads a long system text and its tools again.
- Each model keeps its own tool list, so switching back does not read it again.
- Ling 3.0 Tiny now measured on a Raspberry Pi 5 (8 GB): it wrote about 10 words a second in
  short chats and 7 in long ones, and read about 70 words a second.

## 0.5.0

- A new kind of model to choose: Ling 3.0 Tiny (4-bit). It is made of many small parts and
  uses only a few of them for each word. The app keeps the most used parts in memory and
  reads the others from the card. In our test of 48 home jobs (on a PC) it did 42 right
  without thinking, and wrote about 110 words for a job. Not measured on a Pi yet. It
  downloads 4.6 GB when you choose it, and works best with 3 GB of memory or more.
- New setting **Memory for the model (MB)**, only for Ling. 0 = automatic: the app takes what
  is free above your reserve, and gives it back when other apps need it.
- The API lists the model in use under its own name, no longer always `gemma-4-e2b`. A
  program that still sends the old name keeps working. Refresh the model list of your chat
  program after you change the model.
- Gemma: the engine decides better when a guess of the helper is worth its time. By our
  calculation it writes 3 to 9% faster, with the same model and settings. Not measured on
  a Pi yet.

## 0.4.0

- The model can think before it answers, and does so from now on. In our test of 48 home
  jobs with a long system text and 19 tools (on a PC), E2B did 43 right with thinking and
  12 without. It takes longer: about 600 words of thoughts for a job. Switch it off with
  **Think before answering**, or for one request (see the documentation).
- The app no longer steers the model. It adds no line to your messages in long chats, does
  not change or repeat a tool call, and always uses the model's own standard temperature.
  Your program gets each call as the model wrote it, also for a tool that you did not offer.
- A third model to choose: Gemma 4 E4B (4-bit). In the same test it did 46 of 48 right with
  thinking and 31 without. It is about half as fast as E2B by our calculation (not
  measured on a Pi yet) and needs about 3.1 GB of memory and about 8.3 GB on the card.
  E2B stays the default. Nothing is downloaded until you choose it and press Download.
- What the engine remembers of a long chat was a little too coarse. It is now closer to
  the original model, in the same memory. The engine reads your long chat once again after
  the update.
- The dashboard says when a model and a full chat may be too much for the memory that
  the rest of the system leaves.

## 0.3.3

- Long chats use their tools again. Behind a long system text the model often wrote
  about a tool instead of calling it. The app now adds one short line to your messages
  when the system text and tools are long (12,000 letters or more). In a test with
  about 11,000 words of system text and tools, 42 of 44 home commands called a tool;
  without the line it was 23.
- A tool call with normal quotes ("light.kitchen") is read correctly. Before, the
  quotes became part of the name, and the device was not found.

## 0.3.2

- Two chats stay in memory. A short request from another program no longer makes the
  app read your long chat again. Together they take about the memory of one full
  context; if they need more, the one not in use goes.
- A long read that was stopped goes on where it was, also after another request.
- Long chats need less work for every word: earlier words that hardly count for the
  next word are added up with less precision, or not at all.
- The log says for every answer how much of its start was already known.

## 0.3.1

- The longest chat (context window) is now chosen from a list, on the dashboard and on
  the configuration page. It ends at what the model can take, and the dashboard shows
  the memory each length needs. If you had typed another number on the configuration
  page, pick one from the list there before the app starts again.
- The model list names a price only when you filled one in (see Cost), and then from
  the first moment: a usual speed is taken until your own answers are measured.
  Before, it said "0", which some programs show as "no price".
- `GET /v1/models/gemma-4-e2b` answers, as in the OpenAI API. The entry has the name
  of the model in use and the time it was prepared.
- `usage` says how many words were already known (`prompt_tokens_details`).

## 0.3.0

- The app is now called Pi 5 Home LLM.
- A choice of model: Gemma 4 E2B (4-bit), as before and the default, or Gemma 4
  E2B Mobile (2/4-bit). Installed copies keep working without a new download.
- A new model is downloaded only after your click. The present model answers until
  the new one is ready. If the engine cannot start with it, the app goes back.
- "Remove from the card" for a model that is not in use. "Delete" is now "Delete
  all".
- The request list and the log say which model answered.
- Word lists are built from the writing systems in the model's own words, not from
  a fixed set of languages. Lists you have stay. On the command line `--scripts`
  takes the place of `--lang`.
- The fixed answer after a home command is a setting of its own ("Short answer
  after a home command", "Done." as it comes, empty for none). It takes the place
  of the switch "Confirm actions", and the app no longer guesses a language.

## 0.2.2

- The model stays in memory when there is plenty of room: after the idle time it
  is given back only if memory is short. When memory runs low it is given back at
  once, as before.
- The model is loaded right after the app starts, so the first question does not
  wait for it.
- Cores for reading and cores for writing are two settings now (1 to 4 or Auto),
  and they act without a restart. An old "cores" setting is taken over for both.
- A button "Find the fastest" tests them and shows words a second.
- The log page shows where the engine spent its time for each answer.
- A switch "Debug log": many numbers about every answer on the log page, never
  text. It turns itself off after 24 hours.
- Word list: "Build" is now "Build and use" and says next to the button what it did.
  Before, the new list only appeared in the choice above it.
- The API also answers without `/v1` in the address, and its model list names the
  context, the longest advised answer and the price (0).
- A new section "Cost": what the answers cost in electricity and wear, from
  prices you fill in. The API names the price of a word and of each answer.
- For measuring only: the API field `sme_try` changes engine settings without a
  restart.

## 0.2.1

- The log page of the app shows the results of "Test my Pi" and, for every answer,
  its speed, memory and temperature. Numbers only, never the text of a chat.

## 0.2.0

- The app can answer: its own engine (`sme`) with Gemma 4 E2B, 4-bit.
- The model is now Gemma 4 E2B with its small helper model (3.4 GB download),
  prepared once on the Pi (1.6 GB more).
- Chat box on the dashboard and an OpenAI-style API (off by default, no key).
- Tool calls (`tools`, `tool_choice`) and `json_schema` answers in the API, also for
  long tool lists such as those of Home Assistant (tested with a made-up list, not
  with a real Home Assistant).
- After an action that worked, the app says "Done." if the model writes nothing.
- What the model read of a long tool list is kept in a file and loaded again, so
  that it need not be read after a restart or another chat (`keep_tool_list`).
- A Stop button; an answer stops when the page or the client goes away.
- Request log (numbers only), speed and guess figures, layer map, word lists.
- The model's memory is given back when quiet or when memory runs low.
