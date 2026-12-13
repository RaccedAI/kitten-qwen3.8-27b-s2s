#!/usr/bin/env bash
# Set up (first run only), start the LLM server, then hand the arguments to s2s.py:
#   bash run.sh                                   talk through the system mic; Ctrl-C quits
#   bash run.sh --headphones                      same, and talking over the reply interrupts it
#   bash run.sh samples/question.wav reply.wav    one turn from a recording
#   bash run.sh "What is two plus two?" reply.wav one turn from typed text
#   bash run.sh bench/bench_latency.py            run a script against the started server
# MODEL=/path/to.gguf serves another GGUF. Needs uv and llama-server (brew install llama.cpp), found on PATH or
# via LLAMA_SERVER=/path/to/llama-server. HF_HUB_OFFLINE=0 allows a Hub repo id in S2S_ASR / S2S_TTS.
# LLAMA_ARGS holds extra flags for the LLM server. Its default, "--spec-type draft-mtp", drafts with the model's own
# draft head: on an M1 Pro the LLM writes 30% faster alone and 60% faster while the voice shares the GPU, for about
# 2 GB more memory. LLAMA_ARGS= (empty) turns that off.
# ASR_MODEL=asr.gguf ASR_MMPROJ=mmproj.gguf serves the ASR from llama.cpp as well, instead of torch (about half the
# ASR time on an M1 Pro). Both files come from llama.cpp's convert_hf_to_gguf.py, the second with --mmproj, run on a
# copy of models/kitten-asr-small-enhanced with "architectures": ["Qwen3ASRForConditionalGeneration"] in its
# config.json.
# On Linux with an NVIDIA GPU of compute capability 7.5 or newer (RTX 20 series and later, not a V100), the
# expressive voice runs on vLLM, which is several times faster than kittenml's PyTorch backend: tts_server.py, from
# its own venv (.venv-vllm, made on the first run: vLLM needs other versions of torch and transformers than the ASR).
# It needs gcc, and its first start compiles kernels for a few minutes. If it cannot start, the PyTorch voice is
# used. TTS_VLLM=0 skips it; S2S_VLLM='{"gpu_memory_utilization": 0.3}' lays vllm_options (JSON) over the defaults.
set -euo pipefail
cd "$(dirname "$0")"
# Not 8091/8092: a server left running by the old pack must never be mistaken for this one.
PORT=8093
ASR_PORT=8094
TTS_PORT=8095
LLAMA=${LLAMA_SERVER:-llama-server}

if [ ! -x .venv/bin/python ]; then
  # uv's own Python, not the system's: torch and vLLM compile GPU kernels against Python.h, which a system Python
  # can lack (Ubuntu's without python3.12-dev: "fatal error: Python.h: No such file or directory", and no vLLM voice).
  uv venv -p 3.12 --managed-python .venv
  uv pip install -p .venv/bin/python -r requirements.txt
fi
# Every model is in models/, so nothing is fetched at run time (set it to 0 to use a Hub repo id in S2S_ASR/S2S_TTS).
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

PIDS=
# Wait for the servers to be gone: the next run must not find one that is still shutting down and reuse it.
# "|| true": a server that already died (the voice on vLLM can) must not stop the others from being waited for, and
# the status of the kill is not the status of the run.
trap '[ -z "$PIDS" ] || { kill $PIDS 2>/dev/null || true; wait $PIDS 2>/dev/null || true; }' EXIT
up() { curl -sf "localhost:$1/health" >/dev/null; }
wait_up() {  # wait_up PORT PID LOG: wait until the server answers; if it died instead, show the end of its log and fail
  until up "$1"; do
    kill -0 "$2" 2>/dev/null || { tail -20 "$3"; return 1; }
    sleep 0.5
  done
}
serve() {  # serve PORT LOG ARGS...: start a llama-server in the background and wait until it answers
  local port=$1 log=$2
  shift 2
  command -v "$LLAMA" >/dev/null || { echo "llama-server not found: macOS: brew install llama.cpp; Linux: the ubuntu-cuda build from https://github.com/ggml-org/llama.cpp/releases; or set LLAMA_SERVER=/path/to/llama-server"; exit 1; }
  "$LLAMA" "$@" --port "$port" -ngl 99 --jinja >"$log" 2>&1 &
  PIDS="$PIDS $!"
  wait_up "$port" $! "$log" || exit 1
}
vllm_gpu() {  # Linux, and the first NVIDIA GPU is one vLLM's standard build runs on
  [ "$(uname -s)" = Linux ] && nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
    awk -F. 'NR == 1 { ok = $1 > 7 || $1 == 7 && $2 >= 5 } END { exit !ok }'
}
voice() {  # set up (first run only) and start the expressive voice on vLLM; fails if either does not work
  if [ ! -x .venv-vllm/bin/python ]; then
    # The same kittenml as requirements.txt, with its vLLM extra, and the spaCy model its text front end needs.
    { uv venv -p 3.12 --managed-python .venv-vllm && uv pip install -p .venv-vllm/bin/python "kittenml[vllm]==0.9.9" \
      "$(grep '^en_core_web_sm' requirements.txt)"; } || { rm -rf .venv-vllm; return 1; }
  fi
  echo "starting the voice on vLLM (about a minute; the very first start compiles kernels for a few more)..."
  .venv-vllm/bin/python tts_server.py $TTS_PORT >tts.log 2>&1 &
  PIDS="$PIDS $!"
  wait_up $TTS_PORT $! tts.log
}

if ! up $PORT; then
  MODEL=${MODEL:-$(.venv/bin/python -c 'import json; print(json.load(open("config.json"))["llm"]["path"])')}
  [ -f "$MODEL" ] || { echo "GGUF not found: $MODEL (bash pull_models.sh fetches it)"; exit 1; }
  # One slot, no host-RAM prompt cache (it would copy the whole slot at each context compression), thinking off.
  # shellcheck disable=SC2086  # LLAMA_ARGS is a list of extra flags, split on purpose
  serve $PORT llama.log -m "$MODEL" -c 8192 -np 1 --cache-ram 0 --reasoning off ${LLAMA_ARGS---spec-type draft-mtp}
fi
if [ -n "${ASR_MODEL:-}" ]; then
  # One slot and no prompt cache: every turn is new audio, so nothing is reused (the cache would grow 20 MB a turn).
  up $ASR_PORT || serve $ASR_PORT llama-asr.log -m "$ASR_MODEL" -c 4096 -np 1 --cache-ram 0 \
    --mmproj "${ASR_MMPROJ:?is needed too: the audio projector GGUF}"
  export S2S_ASR_URL=http://127.0.0.1:$ASR_PORT/v1/chat/completions
fi
# Last, so vLLM sees the GPU memory the llama-servers left. Only for the bundled expressive voice (S2S_TTS unset).
if [ "${TTS_VLLM:-1}" != 0 ] && [ -z "${S2S_TTS:-}" ] && vllm_gpu; then
  if up $TTS_PORT || voice; then
    export S2S_TTS_URL=http://127.0.0.1:$TTS_PORT
  else
    echo "[the voice did not start on vLLM (see above, and tts.log): using the PyTorch voice. TTS_VLLM=0 skips the attempt]"
  fi
fi

case "${1:-}" in
  *.py) .venv/bin/python "$@" ;;
  *) .venv/bin/python s2s.py "$@" ;;
esac
