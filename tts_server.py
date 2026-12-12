"""The expressive voice on kittenml's vLLM backend, as a local server. Linux with an NVIDIA GPU only.

vLLM 0.31 needs transformers 5 and torch 2.13, and Kitten-ASR in kittenml 0.9.9 needs transformers 4, so the voice
gets its own venv (.venv-vllm) and its own process. run.sh starts it and sets S2S_TTS_URL; s2s.RemoteTTS is the client.

  .venv-vllm/bin/python tts_server.py [PORT]    (default 8095)
  GET  /health   -> {"sample_rate": 24000}
  POST /         <- {"text": ..., and any other argument of KittenTTS.generate()}
                 -> the audio: mono float32 samples, little-endian
Env: S2S_VLLM (kittenml's vllm_options as JSON, laid over the defaults below).
"""
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# 4-bit weights: exact for this model, whose weights are ternary, and the fastest mode kittenml measured.
VLLM = {"quantization": "w4a16"}
# vLLM's share of the GPU. Its default is half the card, and it refuses to start when that much is not free, which
# next to the LLM server it is not. 4 GiB is the 4-bit weights (1.4), working memory (about 0.7) and a cache for four
# full-length requests (1.9). S2S_VLLM='{"gpu_memory_utilization": 0.3}' sets a share of your own, as a fraction.
VLLM_GIB = 4


def server(tts, port):
    """An HTTP server on localhost that speaks with `tts`, one request at a time. Port 0 picks a free one."""
    class Handler(BaseHTTPRequestHandler):
        def answer(self, code, body, kind):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # /health: run.sh waits for it, and the client asks it for the sample rate
            self.answer(200, json.dumps({"sample_rate": tts.sample_rate}).encode(), "application/json")

        def do_POST(self):
            try:
                kw = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                wav = np.asarray(tts.generate(kw.pop("text"), **kw), "<f4").tobytes()
            except Exception as e:  # no audio tokens, a bad argument: that sentence fails, the server stays up
                return self.answer(500, repr(e).encode(), "text/plain")
            self.answer(200, wav, "application/octet-stream")

        def log_message(self, *args):  # not a line per sentence
            pass
    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    from kittenml import KittenTTS
    from kittenml.kittentts2 import vocoder
    cfg = json.loads((ROOT / "config.json").read_text())["tts"]
    decoder = ROOT / cfg["decoder"]["path"]
    if decoder.exists():  # as in s2s.py: its one Hub call fetches this decoder, so hand it the bundled copy
        vocoder.hf_hub_download = lambda **kw: str(decoder)
    import torch
    share = VLLM_GIB * 2**30 / torch.cuda.mem_get_info()[1]  # vLLM takes its share as a fraction of the whole card
    options = {**VLLM, "gpu_memory_utilization": round(share, 4), **json.loads(os.environ.get("S2S_VLLM") or "{}")}
    tts = KittenTTS(str(ROOT / cfg["path"]), backend="vllm", vllm_options=options)
    # run.sh stops this with SIGTERM: leave through a normal exit, so kittenml's exit hook stops vLLM's engine process.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    server(tts, int(sys.argv[1]) if len(sys.argv) > 1 else 8095).serve_forever()


if __name__ == "__main__":  # the guard is needed: vLLM's worker process imports this file again
    main()
