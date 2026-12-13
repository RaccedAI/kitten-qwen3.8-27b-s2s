---

license: other
license_name: mixed-apache-2.0-and-stellon-labs-community
license_link: https://huggingface.co/RaccedAI/kitten-qwen3.8-27b-s2s/blob/main/NOTICE
language:

- en
pipeline_tag: audio-to-audio
tags:
- speech-to-speech
- voice-assistant
- cascaded
- automatic-speech-recognition
- text-to-speech
- emotion
- voice-isolation
- llama.cpp
- on-device

---

![kitten-qwen, voice-to-voice LLM](https://huggingface.co/RaccedAI/kitten-qwen3.8-27b-s2s/resolve/main/logo.webp)

# Kitten + Qwen3.8-27B speech-to-speech

A local voice assistant: you talk (or type), it answers out loud. It hears how you said something as well as what you said, answers in a voice that can sound happy, tender or stern, cleans up a noisy microphone first, and summarizes old turns instead of forgetting them. It runs on an Apple Silicon Mac or on a Linux machine with an NVIDIA GPU.

**This is a pipeline of existing models, not one end-to-end speech model.** [Kitten ASR Small Enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) turns your speech into text and marks how it was said, [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) (a Q3_K_M GGUF by [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), served by llama.cpp) writes the reply, and [KittenTTS 2](https://huggingface.co/KittenML/kitten-tts-2) (1.7B, with its audio decoder from [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo)) speaks it with emotion. A smaller voice, [KittenTTS 2 nano](https://huggingface.co/KittenML/kitten-tts-2-nano), is included as a fast fallback. [Inworld Voice Isolator](https://huggingface.co/inworld/voice-isolator) removes background sound from your microphone audio, and [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) and Silero VAD decide when you have finished talking. All the weights are in this repository (about 17.4 GB), with the code that chains them.

**Powered by KittenML.**

*Unofficial community project. Not affiliated with or endorsed by KittenML, Stellon Labs, Alibaba/Qwen, bartowski, Inworld, Resemble AI or Daily.*

## Listen

All three clips are synthetic. The question is KittenTTS 2's voice Bruno with an `[excited]` tag. The reply is the pipeline's own answer, spoken in the default voice, Claire. The third clip is the question again with synthetic chords, noise and a second synthetic voice added, louder than the voice (see Voice isolation).

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen3.8-27b-s2s/resolve/main/samples/question.wav" type="audio/wav"></audio>

> I just got the job I wanted. How should I celebrate tonight?

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen3.8-27b-s2s/resolve/main/samples/reply.wav" type="audio/wav"></audio>

> That is fantastic news! Treat yourself to your favorite meal tonight. You have absolutely earned it.

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen3.8-27b-s2s/resolve/main/samples/question_noisy.wav" type="audio/wav"></audio>

> The same question under background that is louder than the voice.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and llama.cpp, and one of these machines: an Apple Silicon Mac with 32 GB of memory and other heavy apps closed, or a Linux machine with an NVIDIA GPU of 24 GB or more. You need about 20 GB of disk. See Memory below.

- **macOS on Apple Silicon:** `brew install llama.cpp`.
- **Linux with an NVIDIA GPU:** download the `ubuntu-cuda` build from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). The tested file is `llama-b12110-bin-ubuntu-cuda-12.8-x64.tar.gz`, which needs the CUDA 12.8 runtime libraries (for example from the `nvidia/cuda:12.8.2-runtime-ubuntu24.04` image) and `libgomp1`. Then run `export LLAMA_SERVER=/path/to/llama-server` and put its folder on `LD_LIBRARY_PATH`. The Python packages on Linux (torch 2.15 with CUDA 13 wheels) need a driver that supports CUDA 13. On a GPU of compute capability 7.5 or newer (RTX 20 series and later, not a V100) the expressive voice runs on vLLM, which also needs `gcc` and 8.5 GB more disk; see The voice on vLLM below.

```sh
hf download RaccedAI/kitten-qwen3.8-27b-s2s --local-dir kitten-qwen3.8-27b-s2s
cd kitten-qwen3.8-27b-s2s
bash run.sh                                          # talk, or type a line; Ctrl-C quits
bash run.sh --headphones                             # same, and talking over the reply interrupts it
bash run.sh samples/question.wav reply.wav           # one turn from a recording, no mic needed
bash run.sh "What should I cook tonight?" reply.wav  # one turn from typed text
S2S_TTS=models/kitten-tts-2-nano bash run.sh         # the fast voice
```

The first run creates `.venv` and installs the pinned packages (on Linux with an NVIDIA GPU also `.venv-vllm`); after that nothing is downloaded (`run.sh` sets `HF_HUB_OFFLINE=1`). On a Mac the first live run asks for microphone access for your terminal app.

From Python, in the same folder (the LLM server must be running; `run.sh` starts one, or set `S2S_LLM`):

```python
import numpy as np, soundfile as sf
from s2s import S2S

bot = S2S()
audio, sr = sf.read("samples/question.wav", dtype="float32")
chunks = [wav for sentence, wav in bot.reply((audio, sr))]  # or bot.reply("typed text")
sf.write("reply.wav", np.concatenate(chunks), bot.sample_rate)
bot.compact()  # between turns: summarize the old part of a long conversation
```

`bash pull_models.sh` fetches `models/` from this repository. `bash pull_models.sh --upstream` instead rebuilds `models/` from the seven original repositories at the pinned revisions and checks the SHA-256 of the five large weight files.

## What is inside

| Job | Model | Where | Size | License |
|---|---|---|---|---|
| Hears | [Kitten ASR Small Enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) (780M parameters) | `models/kitten-asr-small-enhanced/` | 1.58 GB | Apache-2.0 |
| Thinks | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Q3_K_M GGUF by [bartowski](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), text only | `models/Qwen3.8-27B-Q3_K_M.gguf` | 13.4 GB | Apache-2.0 |
| Speaks, with emotion (default) | [KittenTTS 2](https://huggingface.co/KittenML/kitten-tts-2) (1.7B), 115 voices, default Claire | `models/kitten-tts-2/` | 1.03 GB | Stellon Labs Community License |
| Its audio decoder | S3Gen from [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | `models/chatterbox-turbo/` | 1.06 GB | MIT |
| Speaks, fast fallback | [KittenTTS 2 nano](https://huggingface.co/KittenML/kitten-tts-2-nano), English, no emotion in the voice | `models/kitten-tts-2-nano/` | 29 MB | Apache-2.0 |
| Cleans the microphone audio | [Inworld Voice Isolator v1](https://huggingface.co/inworld/voice-isolator) (offline checkpoint) | `models/voice-isolator/` | 256 MB | Apache-2.0 |
| Knows when you are done | [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) | `models/smart-turn-v3.2-cpu.onnx` | 8.7 MB | BSD-2-Clause |

Silero VAD comes with its pip package (MIT). `config.json` records the source repository and revision of every bundled file. The Qwen vision projector is not included, so the language model is text only. `models/kitten-tts-2/voices/voices.json` lists the 115 voices. The nano voices are Eleanor, Martha, Serena (its default here), Iris, Grace, Edith, Otis, Vincent, Max and Danny.

The "Use this model" buttons the Hub shows for llama.cpp, Ollama or LM Studio run only the text model in this repo, not the voice pipeline.

## Emotion and prosody

**Emotion in.** The recognizer does not only write down your words, it marks how you said them. This pipeline passes those marks to the LLM instead of throwing them away. A real console line:

```
you: [excitement]I just got the job I wanted. How should I celebrate tonight?[/excitement]
```

A span such as `[Happy]...[/Happy]` or `[Whispering]...[/Whispering]` gives the emotion or the delivery of the words inside it, `((word))` marks emphasis, and `[Pause_long]`, `[Chuckle]` and `[Sigh]` are pauses and sounds. The system prompt tells the LLM what they mean and not to repeat them.

**Emotion out.** The LLM opens each reply with one mood tag that the expressive voice understands: `[mundane] [joyful] [excited] [tender] [sad] [contemplative] [surprised] [nervous] [stern] [angry]`. Where a person would, it may add `<laugh> <sigh> <gasp> <giggle> <um>` and `(((emphasis)))`. A reply on the console:

```
bot: [joyful]That is fantastic news!
bot: Treat yourself to your favorite meal tonight.
bot: <giggle> You have absolutely earned it.
```

The code keeps only markup the voice knows, because anything else in brackets would be read aloud. The voice takes one mood per call, so the mood is repeated for every sentence. With the nano voice all markup is removed before speaking.

As a round trip, that spoken reply was fed back into the recognizer, which heard: `[Happy]That is ((fantastic)) news. [Pause_long] Treat yourself to your ((favorite)) meal tonight. [Chuckle] [Pause_long] You have ((absolutely)) earned it.[/Happy]`.

Be realistic about it. KittenML calls these tags beta: they steer delivery rather than guarantee it. Laughs, sighs and emphasis are clear. The difference between two moods on a neutral sentence is mostly pacing. And the recognizer's emotion marks follow the meaning of the words as much as the sound of the voice.

## Voice isolation

Each utterance can be cleaned before recognition, so the words and the emotion marks come from the voice alone. Because isolation costs time, it runs only when the turn has audible background: when the last 0.15 s of the turn is louder than 6% of its overall level (the constant `NOISY`). `S2S_ISOLATE=0` turns it off. If what is left after isolation is under 10% of the turn's level (`QUIET`), the turn is treated as background only and ignored.

Here is what that does with `samples/question_noisy.wav`, the sample question under synthetic background that is louder than the voice. On all three test machines the isolated audio was transcribed word for word and the raw audio was not. These lines are from the M1 Pro. With the isolator, the pipeline hears `[Happy]I just got the job I wanted. [Pause_medium] How should I celebrate tonight?[/Happy]` and answers `[excited] That is fantastic news! ...`. With `S2S_ISOLATE=0` it hears `[Sad][Whispering]I just got the job I want. [Pause_long] How could I ((fail)) them tonight?[/Whispering][/Sad]` and consoles the user: `[sad] You wouldn't fail them. You've earned this. Take a deep breath.`

Limits:

- With milder background (10 dB below the voice) the recognizer produced the same transcript with and without the isolator.
- The isolator keeps the loudest voice, so a second talker at a similar level is not removed.
- It needs GPU memory, which is tight on a 24 GB card (see Memory).

## Context compression

Instead of forgetting old turns, the assistant summarizes them. Once the conversation passes about 2,000 tokens (`CTX_TOKENS`, estimated as characters divided by 3), the LLM is asked, while nobody is talking and the last reply has finished playing, to write notes of under 80 words. The notes have to begin with "The user": a reply that does not is not a summary, so it is dropped and the summary is tried again after the next turn. The conversation then continues as the system prompt, the summary and the last 4 messages (`KEEP`), and the next summary folds the previous one in. If a new turn arrives meanwhile, the attempt is abandoned at no cost, unless the context is above about 5,000 tokens (`CTX_MAX`, of the server's 8,192), in which case that one turn waits.

From Python, call `bot.compact()` between turns. If it is never called, `reply()` cuts the history to the last 4 messages once it passes `CTX_MAX`.

It is built this way so the LLM server can reuse its cache: the request that asks for the summary is the unchanged conversation plus one question. Measured, a normal turn makes the server read only the 20 to 30 new tokens, the summary request about 128, and each compression is followed by one re-read of about 420 to 430 tokens.

`bench/bench_context.py` checks that nothing important is lost. It lowers the threshold to 600 so compression triggers quickly, then runs 14 turns, of which the first three state a name, a city, a dog's name and an allergy, followed by two recall questions. On a rented RTX 3090 (December 2026, not machine B) it passed two times out of three: 3 or 4 compressions, the context at 486 to 536 estimated tokens after each, and both recall questions answered correctly (for example "Your dog is Biscuit. You live in Lisbon." and "You are Marguerite. You are allergic to peanuts."). The third run failed for the reason in the last paragraph of this section. One summary took 1.7 to 1.9 s there. On the M1 Pro one takes about 19 s; that was timed with the earlier, shorter request described next.

One conversation says little, so the summary request was counted over 48 conversations each way on that 3090 (24 with the pack as it is, 12 with the LLM's draft head off and 12 on llama.cpp b12977; the three agreed), and that changed it. An earlier, shorter wording had passed its one run on each machine of the Measured section. Counted, it lost the name in 12 of 48 conversations: one summary said "Marguerite lives in Lisbon" and the next said "User lives in Lisbon". The current wording asks for notes that begin with "The user", tells the LLM to start from the earlier summary, and puts what you told it about yourself first. With it the summaries kept all four facts in 48 of 48 conversations. All 199 of them began as asked, so none was dropped. The request is 128 tokens instead of 77, and a summary took about 0.1 s longer.

The benchmark still fails in about one conversation in five, and not because of the compression. In 9 of the 48 conversations with the current request (5 of the 48 with the earlier one) the LLM answered the last question, "What is my name, and what am I allergic to?", with a mood tag and no words, such as `[mundane]` or a mangled `[jjoyful]`, although the summary held both facts. It did that as often with its draft head off, and asked the same question again from the same history it answered correctly seven times in eight. Counting those, the benchmark passed in 39 of 48 conversations with the current request and in 31 of 48 with the earlier one.

## How it stays responsive

- **It starts answering before it is sure you are done.** After 0.2 s of silence the speech is transcribed and the reply is prepared in the background. If you keep talking, that attempt is dropped; if you stay quiet, the reply is ready to play.
- **It judges whether you sound finished.** Smart Turn listens to how the turn ended: 0.8 s of silence ends a turn that sounds complete, 2 s one that does not, so a pause mid-thought is less likely to be cut off.
- **Speech starts with the first clause.** The first chunk sent to the voice may end at a comma, and later sentences are spoken as the LLM writes them, through one continuous audio stream. Later clauses of at least 6 words may also be spoken at a comma (`CLAUSE_WORDS`), because a slow LLM takes seconds to finish a long sentence.
- **The LLM drafts with its own draft head.** The server runs with `--spec-type draft-mtp` (set in `LLAMA_ARGS`, on by default), which makes the LLM write faster.
- **On NVIDIA the expressive voice runs on vLLM.** See the next section.
- **You can interrupt it** with `--headphones`: half a second of your speech stops the reply, and the assistant remembers only the part you actually heard.
- `--aec` **(experimental)** does the same on speakers, using WebRTC echo cancellation so it does not hear itself. See the limitations.

## The voice on vLLM

kittenml's default PyTorch backend for the expressive voice is bound by single-thread CPU speed. On Linux with an NVIDIA GPU of compute capability 7.5 or newer, `run.sh` instead serves the voice from kittenml's vLLM backend with 4-bit weights, which are exact for this model because its weights are ternary. Measured here it is about four times faster than the PyTorch voice, also on a host with a slow CPU.

Both voices on the same rented host on the same day (December 2026), with the LLM server loaded next to them. Host D is an RTX 3090 (24 GB) with an AMD Ryzen 5 5600G; host E is an A40 (45 GB) with an Intel Xeon Gold 6138 at 2.0 GHz, a slow single thread. From `bench/bench_tts.py` (median of three) and `bench/bench_latency.py 5` (median, min-max):

| | D: PyTorch | D: vLLM | E: PyTorch | E: vLLM |
|---|---|---|---|---|
| Opening clause, 3.2 to 3.6 s of audio | 2.40 s | 0.67 s | 2.95 s | 0.80 s |
| Synthesis time / audio time, over six texts | 0.66-0.75 | 0.16-0.20 | 0.82-0.89 | 0.19-0.25 |
| First audio, default policy | 5.30 (4.63-6.34) | 4.01 (3.96-4.06) | 5.58 (5.00-6.51) | 3.74 (3.15-4.43) |
| First audio, whole first sentence | 5.59 (4.83-6.45) | 4.19 (3.79-5.53) | 5.77 (5.61-6.72) | 3.61 (3.37-4.04) |
| First audio, default policy, with `--ctx-checkpoints 0` (see below) | 4.43 (3.68-4.60) | 2.53 (2.39-2.76) | not measured | not measured |
| Peak GPU memory in the latency benchmark | not captured | 22.0 GB | 21.8 GB | 22.9 GB |

These two hosts are not machines B and C of the next section, and their first-audio times are not comparable with that section's: compare within a host.

Host D shows why. There the LLM server spent about 2 s on every new prompt before its first token (1 s when the prompt was a repeat), although only 25 of its tokens were new. The time goes into the context checkpoints llama.cpp saves for this model: with `--ctx-checkpoints 0` the server re-reads the whole prompt instead, and on host D that took 0.29 s for 270 tokens. That host's GPU sits on a 4-lane PCIe link, which is the likely reason; on host E a turn's prompt took 0.4 s with checkpoints on. If `llama.log` shows a `prompt eval time` of seconds for a few dozen tokens, try `LLAMA_ARGS="--spec-type draft-mtp --ctx-checkpoints 0"`. The cost is that a turn then re-reads the whole conversation, which grows with its length (it is summarized at about 2,000 tokens). Leave checkpoints on where reading is slow: on the M1 Pro a new 266-token prompt took 5.0 s without them and 0.9 s with them.

- **Its own venv and process.** vLLM 0.31 needs transformers 5 and torch 2.13, and Kitten-ASR in kittenml 0.9.9 needs transformers 4. So the first run builds a second venv, `.venv-vllm` (`kittenml[vllm]`), and `run.sh` starts `tts_server.py` from it on port 8095, next to the LLM server. `s2s.py` then sends each sentence to it (`S2S_TTS_URL`).
- **What it needs.** `gcc`, a driver that supports CUDA 13, 8.5 GB of disk for the venv, and a first start that compiles kernels for a few minutes. Later starts take about a minute.
- **Memory.** vLLM takes a share of the GPU up front, half the card by default, and refuses to start when that much is not free. The server gives it 4 GiB instead (`VLLM_GIB` at the top of `tts_server.py`): the 4-bit weights, working memory and a cache for four full-length requests.
- **Fallback.** If the voice cannot start on vLLM, `run.sh` prints the reason and uses the PyTorch voice (verified on host D, with vLLM refusing to start and with the GPU reported as a V100). `TTS_VLLM=0` skips vLLM. The Mac, the nano voice and a voice set with `S2S_TTS` never use it.

## Measured

The NVIDIA columns of this section are kittenml's PyTorch voice, measured before the voice ran on vLLM; the section above has both voices side by side.

Three machines, December 2026. Machine A is an Apple M1 Pro with 32 GB, macOS, llama.cpp b12110 (Homebrew 0.9.0); other apps held about 10 GB during the runs and the machine was swapping. Machine B is an NVIDIA RTX 3090 (24 GB) with an AMD Ryzen 5 5600X, in an Ubuntu 24.04 container, with the b12110 CUDA build of llama.cpp. Machine C is an NVIDIA A40 (45 GB) with an AMD EPYC engineering-sample CPU (128 threads visible, slow single thread), with the same software. B and C were rented on Vast.ai and installed from nothing (uv, the release build of llama.cpp, `pull_models.sh --upstream`, `run.sh`). The test suite passed on all three.

Seconds from the end of your speech to the first reply audio, with the sample question replayed as if it came from the mic. Five runs per cell, median (min-max), from `bash run.sh bench/bench_latency.py 5`:

| Voice and policy | M1 Pro | RTX 3090 | A40 |
|---|---|---|---|
| Expressive, default (head start, first chunk may end at a comma) | 8.22 (6.37-8.56) | 3.64 (3.08-4.10) | 5.32 (4.34-5.36) |
| Expressive, head start, whole first sentence | 7.76 (6.55-7.97) | 3.77 (3.49-3.96) | 4.32 (4.24-4.70) |
| Expressive, fixed 0.7 s endpoint | 8.40 (6.14-9.72) | 3.67 (3.43-4.28) | 5.56 (4.67-5.95) |
| Nano, default | 2.84 (2.81-2.87) | 1.58 (1.54-1.60) | 2.41 (2.33-2.50) |
| Nano, head start, whole first sentence | 2.83 (2.80-3.50) | 1.55 (1.50-1.71) | 2.48 (2.39-2.61) |
| Nano, fixed 0.7 s endpoint | 3.29 (2.98-3.94) | 2.02 (1.97-2.12) | 2.83 (2.69-3.05) |

The M1 Pro's expressive rows vary from run to run because that machine was short of memory: an earlier run of the same benchmark gave a median of 6.88 s for the default row.

With a 1.2 s pause in the middle of a question, the fixed endpoint answered only the first half on every machine. The current logic waited and answered the whole question, with first audio 6.52 s (expressive) and 3.22 s (nano) after it ended on the M1 Pro, 3.37 s and 2.03 s on the 3090, and 4.61 s and 2.32 s on the A40.

Stage by stage:

| Stage | M1 Pro | RTX 3090 | A40 |
|---|---|---|---|
| LLM alone, tokens per second, draft head on | 8.0 | 58.9 | 55.8 |
| LLM alone, draft head off | 6.1 | not measured | 36.5 |
| LLM while the expressive voice shares the GPU (draft head on) | 6.8 median | not measured | 55 median |
| Recognizer, 4.9 s clip | 0.8 s | 0.77 s | 1.2 s |
| Isolator, per second of audio | 0.35 s | 0.11 s | 0.13 s |
| Expressive voice alone, 3.5 s opening clause | 1.9-2.1 s | 2.1-2.2 s | 3.1-3.3 s |
| Expressive voice alone, speed relative to real time (synthesis time / audio time) | 0.5 | 0.6 | 0.9 |
| Nano voice, 3 s clause | 0.17 s | 0.21 s | 0.71 s |
| One context summary (the earlier, shorter request) | about 19 s | 2.2-2.4 s | 2.0-2.9 s |

What the tables show. On the Mac, the LLM (6 to 8 tokens a second) and the expressive voice share one GPU, which is why first audio takes 7 to 8 s there, and why the nano voice (which runs on the CPU) is the practical choice for conversation on that class of machine. On the NVIDIA machines the LLM is fast and the expressive voice is the bottleneck, because kittenml's PyTorch backend for it is bound by single-thread CPU speed: the A40 host's slow CPU gives 28 codec tokens a second where real time needs 25, and the 3090's desktop CPU does better. On the M1 Pro the draft head made the LLM about 30% faster alone and about 60% faster while the voice was working, and brought first audio forward by 0.6 to 1.0 s; on the A40 it made the LLM 53% faster.

### Memory

- **M1 Pro:** llama-server takes 15.6 GB with the draft head (13.5 GB without it: `LLAMA_ARGS=`). The Python side takes 9.0 GB with the expressive voice and 4.0 GB with nano (as `top` reports its memory after a noisy turn), so about 25 GB or 20 GB in all. With other apps open the machine swaps, and everything gets slower.
- **NVIDIA:** llama-server takes 13.9 GB of GPU memory (13.0 GB without the draft head). The speech models take 7.0 GB at rest (about 2 GB with nano). The isolator needs up to 7 GB more for a moment on turns of 8 s or longer.
- **On a 24 GB card** that last step does not fit next to the expressive voice. The measured peak was 20.8 GB with the isolator idle. When a noisy turn made the isolator run, it ran out of memory, and the pack now prints one line, switches the isolator off for the session and carries on (verified on the 3090: the turn completed, peak 21.3 GB). With the nano voice the isolator fits on 24 GB (21.3 GB peak).
- **With the voice on vLLM** the peak is about 1 GB higher than with the PyTorch voice: on host E 22.9 GB against 21.8 GB with the isolator idle, and 26.7 GB against 25.6 GB on a noisy turn. On host D's 24 GB the latency benchmark peaked at 22.0 GB, and the isolator ran out of memory on a noisy turn with either voice.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `S2S_VOICE` | `Claire` (expressive voice), `Serena` (nano) | a voice of the model in use; for the nano: Eleanor, Martha, Serena, Iris, Grace, Edith, Otis, Vincent, Max, Danny |
| `S2S_TTS` | `models/kitten-tts-2` | `models/kitten-tts-2-nano` for the fast voice; another KittenTTS folder or Hugging Face repo id also works |
| `TTS_VLLM` (for `run.sh`) | unset: the expressive voice runs on vLLM where the GPU allows | `0` = kittenml's PyTorch voice |
| `S2S_VLLM` (for `run.sh`) | unset: 4-bit weights and 4 GiB of the GPU | kittenml's `vllm_options` as JSON, laid over those defaults, for example `{"gpu_memory_utilization": 0.3}` for a larger share (a fraction of the card) |
| `S2S_TTS_URL` | unset: the voice runs in this process (`run.sh` sets it when it starts the vLLM voice) | URL of a `tts_server.py` that speaks instead |
| `S2S_ISOLATE` | unset: isolate noisy turns | `0` = never isolate |
| `S2S_LLM` | `http://127.0.0.1:8093/v1/chat/completions` | any OpenAI-compatible chat endpoint |
| `S2S_MODEL` | `qwen3.8:27b` | model name sent to that endpoint (llama-server ignores it) |
| `S2S_ASR` | `models/kitten-asr-small-enhanced` | another model folder or Hugging Face repo id |
| `S2S_ASR_URL` | unset: the ASR runs in torch | chat-completions URL of a llama-server holding the ASR as GGUF, which then transcribes instead (`run.sh` sets this when given the two files below) |
| `MODEL` (for `run.sh`) | the bundled GGUF | another GGUF for llama-server |
| `LLAMA_SERVER` (for `run.sh`) | `llama-server` on `PATH` | path to the `llama-server` binary |
| `LLAMA_ARGS` (for `run.sh`) | `--spec-type draft-mtp` | extra flags for the LLM server. The default drafts with the model's own draft head; empty turns that off and saves about 2 GB on the Mac (0.9 GB of GPU memory on NVIDIA) |
| `HF_HUB_OFFLINE` (for `run.sh`) | `1` | `0` allows a Hub repo id in `S2S_ASR` or `S2S_TTS` |
| `ASR_MODEL`, `ASR_MMPROJ` (for `run.sh`) | unset | optional: the ASR as two GGUF files, language model and audio projector (not included; the top of `run.sh` says how to convert them). `run.sh` then serves the ASR from llama.cpp as well, in about half the ASR time on an M1 Pro |

The knobs are constants at the top of `s2s.py`. For turn-taking, raise `SOFT_S` or `DONE_S` if it answers too eagerly, lower `MORE_S` if it waits too long after you finish, and raise `VAD_ON` in a noisy room. Set `FIRST_WORDS = 0` if the comma break at the start of a reply sounds choppy, and `CLAUSE_WORDS = 0` to speak later chunks only at sentence ends. `CTX_TOKENS`, `CTX_MAX` and `KEEP` control context compression. `NOISY` and `QUIET` control when the isolator runs and when a turn counts as background only. `REFERENCE = False` makes the expressive voice about 20% faster, at some cost to how closely it keeps the voice. `THREADS` sets the CPU threads for the small ONNX models.

The LLM stage should work with Ollama (`S2S_LLM=http://localhost:11434/v1/chat/completions`) or LM Studio, since the request is a plain chat completion. That has not been tested; only llama-server has.

## Limitations

- **English only.** The ASR is told to expect English and the replies are written in English.
- **Emotion is steered, not guaranteed.** See Emotion and prosody. The recognizer's marks also become unreliable when the background is louder than the voice.
- **A 27B at Q3 still gets facts wrong sometimes.** It also occasionally answers with a bare `<giggle>`, and its replies are capped at 1,000 tokens.
- **The isolator has limits.** It does not remove a second talker at a similar level, it did not change the transcript with milder background, and on a 24 GB card it can run out of memory next to the expressive voice, in which case it is switched off for the session.
- **Context compression is lossy** and takes about 19s of idle LLM time on the M1 Pro.
- **Memory is tight.** 32 GB is the floor on a Mac.
- **Barge-in needs headphones.** Without them the assistant does not listen while it speaks.
- `--aec` **is experimental.** It has only been checked against a simulated room, never real speakers. It plays at 16 kHz, needs 0.8 s of your speech to interrupt, and only works if your voice reaches the mic louder than the speakers do.
- **Smart Turn can misjudge.** When it thinks you have not finished, the reply comes 2 s after you stop.
- **Pinned packages.** `transformers` must stay below 5 (Kitten-ASR in kittenml 0.9.9 crashes on 5.x), and `mlx` is pinned to 0.32.5.
- The Hub's "Use this model" buttons run only the text model.

## Checks

```sh
.venv/bin/python test_s2s.py           # stubbed models, no mic, about 30 s
bash run.sh bench/bench_latency.py     # the latency table above
bash run.sh bench/bench_context.py     # context compression with the real LLM
.venv/bin/python bench/bench_isolate.py
.venv/bin/python bench/bench_tts.py [models/kitten-tts-2-nano]
bash run.sh bench/bench_tts.py         # on NVIDIA: the same texts through the vLLM voice
.venv/bin/python bench/bench_asr.py models/kitten-asr-small-enhanced mps   # or cuda
```

`test_s2s.py` covers turn events, real-audio endpointing, comma splits, voice markup, playback gating, history after a cancel, barge-in and typed input, mood carry-over and raw history, compaction and the hard cut, the idle summary after a barge-in, echo cancellation on a synthetic room, the voice server round trip, the ASR server request, marks kept, when to isolate, the silence gate, and the isolator running out of memory.

## Licenses and credits

The code, this card and the samples are Apache-2.0. The bundled models are redistributed unmodified under their own licenses, listed above and in `NOTICE`.

**KittenTTS 2 (1.7B) is under the Stellon Labs Community License, which is not an open-source license.** It is free for research and non-commercial use, and for commercial use by people or organizations below US $1,000,000 in annual revenue and in total funding, who must register with Stellon Labs. It also forbids using the model or its output to train or distil other models. A copy is in `models/kitten-tts-2/LICENSE.md`; read it before relying on this summary. If you cannot accept it, delete `models/kitten-tts-2/` and `models/chatterbox-turbo/` and run with `S2S_TTS=models/kitten-tts-2-nano`, which leaves only Apache-2.0, MIT and BSD-2-Clause parts.

- [KittenML/kitten-asr-small-enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced), [KittenML/kitten-tts-2](https://huggingface.co/KittenML/kitten-tts-2) and [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) by KittenML (Stellon Labs); Apache-2.0, except KittenTTS 2 as above
- [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) by the Qwen team, in [bartowski's GGUF quantization](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), Apache-2.0
- [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator) by Inworld AI, Apache-2.0
- [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) by Resemble AI (the S3Gen decoder only), MIT
- [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) by Daily, BSD-2-Clause

The turn-taking ideas come from [huggingface/speech-to-speech](https://github.com/huggingface/speech-to-speech), LiveKit Agents, Pipecat and Kyutai's Unmute.
