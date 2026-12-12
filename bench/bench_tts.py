"""Time the bundled voices on a short opening clause, a medium sentence and a long one, offline, no files written.

Usage (from the folder root): .venv/bin/python bench/bench_tts.py [models/kitten-tts-2 | models/kitten-tts-2-nano] [voice]
On Linux with an NVIDIA GPU, `bash run.sh bench/bench_tts.py` times the 1.7B on vLLM instead (run.sh sets S2S_TTS_URL).
Default: the 1.7B, voice from config.json. The 1.7B is timed with and without a leading [mood] tag; the nano takes none.
"""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from kittenml import KittenTTS
from kittenml.repo import resolve_repo

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text())
repo = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / CFG["tts"]["path"])
big = resolve_repo(repo)[2].get("type") == "KITTEN2"  # same test as S2S.__init__

remote = big and os.environ.get("S2S_TTS_URL")  # run.sh sets it on NVIDIA: time the voice on vLLM, through its server
t = time.perf_counter()
if remote:
    sys.path.insert(0, str(ROOT))
    from s2s import RemoteTTS
    m = RemoteTTS(remote)
elif big:
    from kittenml.kittentts2 import vocoder  # its one Hub call fetches the decoder: hand it the bundled copy
    vocoder.hf_hub_download = lambda **kw: str(ROOT / CFG["tts"]["decoder"]["path"])
    m = KittenTTS(repo, backend="auto")
else:
    m = KittenTTS(repo)
    m.threads = 4  # as S2S.__init__ (THREADS): uncapped, ONNX Runtime starts one thread per host core and crawls
load = time.perf_counter() - t
voices = [] if remote else m.available_voices if big else m.available_voices["en"]  # the nano: a dict per language
voice = sys.argv[2] if len(sys.argv) > 2 else CFG["tts" if big else "tts_fast"]["voice"]
print(f"{Path(repo).name}{' on vLLM' if remote else ''} load={load:.1f}s sr={m.sample_rate} voice={voice} voices={list(voices)[:6]}...")

# What reply() hands the voice: the first chunk ends at a comma after FIRST_WORDS words.
TEXTS = {"clause": "Congratulations, that's wonderful news.",
         "medium": "That is wonderful news, and you absolutely deserve a proper celebration tonight.",
         "long": "Paris is the capital of France, and it has been for over a thousand years, so there is "
                 "plenty of history to see, and a lot of very good food to eat along the way."}
gen = lambda text: (m.generate(text, voice=voice, max_new_tokens=max(200, 6 * len(text)), use_reference_prompt=True)
                    if big else m.generate(text, voice=voice))  # as S2S.speak
gen("Warm up.")  # first call pays one-time setup
for tag in ("", "[excited] ") if big else ("",):
    for name, text in TEXTS.items():
        runs = []
        for _ in range(3):
            t = time.perf_counter()
            n = len(gen(tag + text))
            runs.append((time.perf_counter() - t, n / m.sample_rate))
        g = sorted(r[0] for r in runs)
        print(f"  {name:6s} {tag or 'no tag':10s} gen median {g[1]:.2f}s (min {g[0]:.2f}, max {g[2]:.2f}) "
              f"audio {runs[-1][1]:.2f}s RTF {g[1] / runs[-1][1]:.2f}")
