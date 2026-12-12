"""Time the voice isolator and show what it does to the ASR's transcript. No LLM needed.

Usage (from the folder root): .venv/bin/python bench/bench_isolate.py
Clips: samples/question.wav, samples/question_noisy.wav and 2 s / 8 s lengths of the noisy one (looped if shorter).
"""
import os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s2s

bot = s2s.S2S.__new__(s2s.S2S)  # only hear() is needed: skip the voice and the LLM
device = "mps" if torch.backends.mps.is_available() else None
from kittenml.kittenasr import KittenASR
bot.asr = KittenASR(s2s.ASR, device=device, dtype=torch.float16 if device == "mps" else None)
bot.isolate = s2s.isolator()


def load(name):
    a, sr = sf.read(f"samples/{name}", dtype="float32")
    return resample_poly(a, s2s.MIC_SR, sr).astype(np.float32)


q, noisy = load("question.wav"), load("question_noisy.wav")
fit = lambda x, s: np.tile(x, int(np.ceil(s * s2s.MIC_SR / len(x))))[:s * s2s.MIC_SR]
clips = {"question.wav": q, "question_noisy.wav": noisy, "noisy, 2 s": fit(noisy, 2), "noisy, 8 s": fit(noisy, 8)}
bot.isolate(q)  # warm-up
for name, x in clips.items():
    runs = []
    for _ in range(3):
        t = time.perf_counter()
        out = bot.isolate(x)
        runs.append(time.perf_counter() - t)
    print(f"{name:20s} {len(x) / s2s.MIC_SR:5.2f}s  isolate median {sorted(runs)[1]:.2f}s (min {min(runs):.2f}, max {max(runs):.2f})"
          f"  level kept {np.sqrt(np.mean(out ** 2)) / np.sqrt(np.mean(x ** 2)):.2f}")

print("\nASR transcript of question_noisy.wav:")
for label, iso in (("with isolation", bot.isolate), ("without", None)):
    bot.isolate = iso
    print(f"  {label:15s} {bot.hear(noisy)!r}  {bot.timing()}")
