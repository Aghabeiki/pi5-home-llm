# Pi 5 Home LLM

A Home Assistant app for the Raspberry Pi 5 that runs Gemma 4 E2B with its own
small engine: a chat box, an optional OpenAI-style API and a dashboard that watches
memory. Early version. Four models to choose from, see DOCS.md.

On one Raspberry Pi 5 (8 GB), version 0.4.0 wrote 18 to 20 words (tokens) a second
with Gemma 4 E2B (4-bit) in short chats, and 8 to 11 in a chat of 11,000 words.
