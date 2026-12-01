---
title: East-Frisian-TTS-Test
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "6.33.0"
app_file: app.py
python_version: "3.12.12"
models:
  - VanModers114/East_Frisian_OmniVoice
  - k2-fsa/OmniVoice
tags:
  - text-to-speech
  - east-frisian-low-saxon
  - zerogpu
---

East Frisian Low Saxon text-to-speech with synthetic presets and optional reference recordings.
Generated WAVs include an AudioSeal watermark and provenance metadata.

Uses the [East Frisian adapter](https://huggingface.co/VanModers114/East_Frisian_OmniVoice)
and [OmniVoice weights under CC BY-NC](https://huggingface.co/k2-fsa/OmniVoice/blob/c5fdb5ccb189668d56333f77ba2629f4cd7535f4/README.md#license).
