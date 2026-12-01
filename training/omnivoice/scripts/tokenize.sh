#!/bin/bash
# Tokenize data/manifests/<name>.jsonl -> data/tokens/<name>/{audios,txts}, data.lst (Higgs audio codec).
# Invoked by train.sh from the run directory with the pinned codec.
set -euo pipefail
CODEC=$1
for name in train dev; do
    echo "== tokenizing $name"
    python -m omnivoice.scripts.extract_audio_tokens \
        --input_jsonl "data/manifests/${name}.jsonl" \
        --tar_output_pattern "data/tokens/${name}/audios/shard-%06d.tar" \
        --jsonl_output_pattern "data/tokens/${name}/txts/shard-%06d.jsonl" \
        --tokenizer_path "$CODEC" \
        --nj_per_gpu 1 --loader_workers 4 --shuffle True --skip_errors
    test -s "data/tokens/${name}/data.lst"
done
