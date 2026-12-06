#!/bin/bash
# Prepare the corpus, train the East Frisian LoRA, and render the comparison pack.
# Usage: bash train.sh [output_dir] [extra_recordings_dir | --language-ratio-test run_dir | --pronunciation-test run_dir]
set -euo pipefail
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPTS")"
OUT="${1:-$ROOT/exp/lora}"
BASELINE=""
PRONUNCIATION_BASELINE=""
PREP_ARGS=()
if [[ "${2:-}" == --language-ratio-test ]]; then
    BASELINE=$(realpath -e "${3:?Pass the baseline run directory after --language-ratio-test.}")
elif [[ "${2:-}" == --pronunciation-test ]]; then
    PRONUNCIATION_BASELINE=$(realpath -e "${3:?Pass the rank32-plus105 run directory after --pronunciation-test.}")
elif [[ -n "${2:-}" ]]; then
    PREP_ARGS=(--extra-recordings "$(realpath -e "$2")")
fi
mkdir -p "$OUT"
cd "$OUT"
export OMNIVOICE_RUN_DIR="$PWD"
export PYTHONUNBUFFERED=1
if [[ -e train_lora.json ]]; then
    echo "This run directory already has a training config. Use a new directory." >&2
    exit 1
fi

python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A CUDA GPU with BF16 support is required"; print(torch.cuda.get_device_name(0))'

CONFIG="$ROOT/configs/train_lora.json"
BASE=""
if [[ -n "$BASELINE" ]]; then
    CONFIG="$BASELINE/train_lora.json"
    if [[ ! -s "$BASELINE/data/tokens/train/data.lst" || ! -s "$BASELINE/data/tokens/dev/data.lst" ]]; then
        echo "Missing tokenized train or dev data in $BASELINE" >&2
        exit 1
    fi
elif [[ -n "$PRONUNCIATION_BASELINE" ]]; then
    CONFIG="$PRONUNCIATION_BASELINE/train_lora.json"
    BASE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["init_from_checkpoint"])' "$CONFIG")
    test -f "$BASE/audio_tokenizer/config.json"
    test -f "$PRONUNCIATION_BASELINE/adapter/adapter_model.safetensors"
    python "$SCRIPTS/focus_pronunciation.py" "$PRONUNCIATION_BASELINE/data/manifests" data/manifests
    bash "$SCRIPTS/tokenize.sh" "$BASE/audio_tokenizer"
else
    python "$SCRIPTS/prep_data.py" "${PREP_ARGS[@]}"
    python "$SCRIPTS/make_manifests.py"
    BASE=$(python "$SCRIPTS/paths.py")
    bash "$SCRIPTS/tokenize.sh" "$BASE/audio_tokenizer"
fi

python - "$CONFIG" "$BASE" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
if sys.argv[2]:
    config["init_from_checkpoint"] = sys.argv[2]
else:
    if config.get("resume_from_checkpoint"):
        sys.exit("Use a baseline run initialized from the base model.")
    config["language_ratio"] = 1.0
Path("train_lora.json").write_text(json.dumps(config, indent=2) + "\n")
PY

if [[ -n "$BASELINE" ]]; then
    ln -sT "$BASELINE/data" data
fi

accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 \
    --dynamo_backend no -m omnivoice.cli.train \
    --train_config train_lora.json --data_config "$ROOT/configs/data.json" \
    --output_dir checkpoints

STEP=$(python -c 'import json; print(json.load(open("train_lora.json"))["steps"])')
mkdir -p adapter
cp "checkpoints/checkpoint-$STEP"/{adapter_config.json,adapter_model.safetensors,tokenizer*} adapter/
echo "Adapter: $PWD/adapter"
if [[ -n "$PRONUNCIATION_BASELINE" ]]; then
    python "$SCRIPTS/compare_pronunciation.py" \
        --current "$PRONUNCIATION_BASELINE/adapter" --candidate "$PWD/adapter" \
        --case rueb-seen --case rueb-sand --case fuel-phrase --case fuel-sentence \
        --case wuel --case häen --case short-diecht --case control --case buer \
        --case auerk --case genaau --case aauto-blaau
elif [[ -z "$BASELINE" ]]; then
    python "$SCRIPTS/compare.py"
    echo "Listening pack: $PWD/comparison/index.html"
fi
