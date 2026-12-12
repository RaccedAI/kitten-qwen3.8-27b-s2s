#!/usr/bin/env bash
# Fetch the model weights (about 17.4 GB) into models/. They are kept on Hugging Face, not in the git repository.
#   bash pull_models.sh                     everything run.sh needs, from the pack's own Hugging Face repo
#   bash pull_models.sh --revision <sha>    a specific revision; other `hf download` options pass through too
#   bash pull_models.sh --upstream          rebuild models/ from the original repositories at pinned revisions,
#                                           then check the SHA-256 of the five big files against config.json
# Needs uv.
set -euo pipefail
cd "$(dirname "$0")"

if [ "${1:-}" != --upstream ]; then
  uvx --from huggingface_hub hf download RaccedAI/kitten-qwen3.8-27b-s2s --include "models/*" --local-dir . "$@"
  exit
fi

# pull REPO REVISION DIR FILES-OR-INCLUDES...: hf download takes either file names or --include, never both.
pull() {
  local repo=$1 rev=$2 dir=$3
  shift 3
  uvx --from huggingface_hub hf download "$repo" --revision "$rev" --local-dir "$dir" "$@"
}
# Revisions and hashes are copied from config.json on purpose: plain shell, no JSON parsing. Keep them in step.
pull bartowski/Qwen3.8-27B-GGUF 87410e7b9a5c21e6ca70c0c9cc5237de909fe621 models Qwen3.8-27B-Q3_K_M.gguf
# The ASR list is explicit: an include like *.json would also match the int4/ and int8/ folders.
pull KittenML/kitten-asr-small-enhanced 28484d0fa5eb10320cdfd08280ecef04fe116367 models/kitten-asr-small-enhanced \
  added_tokens.json chat_template.jinja config.json generation_config.json merges.txt model.safetensors \
  preprocessor_config.json special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json
# Only the ternary LM: not lm/model.safetensors, lm/model-tl2-emb4.safetensors, cpp/ or decoders/.
pull KittenML/kitten-tts-2 c93cb7c271baa51d9ae8204d5277988906f235a2 models/kitten-tts-2 --include config.json \
  --include LICENSE.md --include "lm/*.json" --include "lm/*.txt" --include lm/model-ternary.safetensors \
  --include "voices/*" --include "speaker/*"
pull ResembleAI/chatterbox-turbo 749d1c1a46eb10492095d68fbcf55691ccf137cd models/chatterbox-turbo s3gen_meanflow.safetensors
pull KittenML/kitten-tts-2-nano 0843ae614780b04e4260c91b601e374c4b81250d models/kitten-tts-2-nano --include config.json \
  --include vocab.json --include kitten_tts_2_nano_en.onnx --include voices_en.npz --include "g2p/*"
pull inworld/voice-isolator 9b0285b3fe8403aa8e2f1dbb2165a80a4294c970 models/voice-isolator denoiser.safetensors LICENSE NOTICE
pull pipecat-ai/smart-turn-v3 f766f81d3cfdf7737ac64aad813d91bbfd56bf93 models smart-turn-v3.2-cpu.onnx

sum() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi; }
check() {  # check FILE SHA256
  [ "$(sum "$1" | cut -d' ' -f1)" = "$2" ] || { echo "SHA-256 MISMATCH: $1"; exit 1; }
  echo "ok $1"
}
check models/voice-isolator/denoiser.safetensors 647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53
check models/kitten-asr-small-enhanced/model.safetensors c30f9a327fbd5c733d8f37c55eff08b3edceb17f82e18814ef50d1569637eea3
check models/kitten-tts-2/lm/model-ternary.safetensors ca8b3b79f405d809829691fce021d17ed8f80c48725ed58e3be619e2a5a2098e
check models/Qwen3.8-27B-Q3_K_M.gguf 14865aaef0b6c26a013538782d366443c7298b11d5df9f0fb829d34d1963f869
check models/chatterbox-turbo/s3gen_meanflow.safetensors d65cb687a2ed581ee6cc297e919ffefa63386944f42364ae13b78a594945514f
