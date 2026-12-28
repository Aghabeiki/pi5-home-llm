# Pi 5 Home LLM

A Home Assistant app for the Raspberry Pi 5 that runs a language model (Gemma 4 E2B or
E4B, or Ling 3.0 Tiny) with its own small engine, or, to compare, E2B Mobile with Google's
engine: a chat, an optional OpenAI-style API and
a page that watches memory. Early version. See DOCS.md.

On one Raspberry Pi 5 (8 GB), version 0.4.0 wrote 18 to 20 words (tokens) a second
with Gemma 4 E2B (4-bit) in short chats, and 8 to 11 in a chat of 11,000 words.
