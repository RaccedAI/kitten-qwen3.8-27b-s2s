"""The automatic context compression, with the real LLM and no audio: a scripted typed conversation whose early turns
state facts, followed by small talk. CTX_TOKENS is lowered so compaction triggers within a dozen turns.

Usage (from the folder root; needs the LLM server, run.sh starts or reuses it): bash run.sh bench/bench_context.py
If llama.log exists, the last requests' prompt-evaluation sizes are shown: a normal turn evaluates only its new message,
a compaction is followed by one larger re-read.
"""
import os, re, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s2s
from s2s import S2S, size

s2s.CTX_TOKENS = 600
BOUND = 2 * s2s.CTX_TOKENS  # one turn's growth between two compact() calls is far less than this
TURNS = ["Hi! My name is Marguerite and I live in Lisbon.",
         "I have a dog called Biscuit, he is a very loud beagle.",
         "I am allergic to peanuts, so I have to be careful with food.",
         "What is a good way to start the morning?",
         "I think I will go for a walk later.",
         "Do you like rainy days?",
         "What is a fun fact about octopuses?",
         "Tell me something about the moon.",
         "I am thinking about learning the guitar.",
         "How long does it take to boil an egg?",
         "What should I read this weekend?",
         "Is coffee better than tea?",
         "Any tips for sleeping well?",
         "Thanks, that was a nice chat."]
RECALL = [("What is my dog's name, and which city do I live in?", ["biscuit", "lisbon"]),
          ("What is my name, and what am I allergic to?", ["marguerite", "peanut"])]

bot = S2S()
bot.speak = lambda text: np.zeros(bot.sample_rate // 10, np.float32)  # this bench is about the context, not the voice
log = Path("llama.log")
mark = log.stat().st_size if log.exists() else 0
summaries, answers = [], []


def turn(text):
    reply = " ".join(s for s, _ in bot.reply(text))
    t = time.perf_counter()
    did = bot.compact()
    took = time.perf_counter() - t
    if did:
        summaries.append((took, bot.history[0]["content"].split("Summary of the conversation so far: ")[-1]))
    return reply, did, took


for i, text in enumerate(TURNS, 1):
    reply, did, took = turn(text)
    print(f"{i:2d}. you: {text}\n    bot: {reply}\n    size {size(bot.history)} tokens, {len(bot.history)} messages"
          + (f"; COMPACTED in {took:.1f}s" if did else ""))
    if did:
        print(f"    summary: {summaries[-1][1]}")
    assert size(bot.history) < BOUND, "context grew past the bound"
print()
for q, _ in RECALL:
    reply, *_ = turn(q)
    answers.append(reply)
    print(f"recall: {q}\n    bot: {reply}")

lows = " ".join(answers).lower()
ok = [len(summaries) >= 2, size(bot.history) < BOUND, all(f in lows for _, fs in RECALL for f in fs)]
print(f"\nverdict: compactions {len(summaries)} (>=2: {ok[0]}), final size {size(bot.history)} < {BOUND}: {ok[1]}, "
      f"facts recalled: {ok[2]} -> {'PASS' if all(ok) else 'FAIL'}")

if log.exists():  # prompt tokens the server evaluated per request, oldest first
    with log.open("rb") as f:
        f.seek(mark)
        new = f.read().decode(errors="replace")
    evals = re.findall(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", new)
    print("\nserver prompt tokens evaluated per request (last 25):", [int(n) for _, n in evals[-25:]])
