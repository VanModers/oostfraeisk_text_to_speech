#!/bin/bash
# Prepare the corpus, train the East Frisian LoRA, and render the comparison pack.
# Usage: bash train.sh [output_dir] [extra_recordings_dir] (GPU and OmniVoice venv required)
set -euo pipefail
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$SCRIPTS")"
OUT="${1:-$ROOT/exp/lora}"
PREP_ARGS=()
if [[ -n "${2:-}" ]]; then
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
python "$SCRIPTS/prep_data.py" "${PREP_ARGS[@]}"
python "$SCRIPTS/make_manifests.py"

BASE=$(python "$SCRIPTS/paths.py")
bash "$SCRIPTS/tokenize.sh" "$BASE/audio_tokenizer"
python - "$ROOT/configs/train_lora.json" "$BASE" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads(Path(sys.argv[1]).read_text())
config["init_from_checkpoint"] = sys.argv[2]
Path("train_lora.json").write_text(json.dumps(config, indent=2) + "\n")
PY

accelerate launch --num_processes 1 --num_machines 1 --mixed_precision bf16 \
    --dynamo_backend no -m omnivoice.cli.train \
    --train_config train_lora.json --data_config "$ROOT/configs/data.json" \
    --output_dir checkpoints

STEP=$(python -c 'import json; print(json.load(open("train_lora.json"))["steps"])')
mkdir -p adapter
cp "checkpoints/checkpoint-$STEP"/{adapter_config.json,adapter_model.safetensors,tokenizer*} adapter/
python "$SCRIPTS/compare.py"
echo "Adapter: $PWD/adapter"
echo "Listening pack: $PWD/comparison/index.html"
