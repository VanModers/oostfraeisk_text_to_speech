"""Shared locations for the East Frisian OmniVoice recipe."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
RUN = Path(os.environ.get("OMNIVOICE_RUN_DIR", ROOT / "exp/lora")).resolve()
CORPUS = REPO / "data/oostfraeisk"
PIPER_MODEL = REPO / "model_piper_multi/oostfraeisk.onnx"
REFERENCES = ROOT / "references"
ADAPTER = RUN / "adapter"

DATA = RUN / "data"
PREPARED = DATA / "prepared"
MANIFESTS = DATA / "manifests"
ALL_MANIFEST = MANIFESTS / "all.jsonl"

BASE_MODEL = "k2-fsa/OmniVoice"
BASE_REVISION = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
LANGUAGE_ID = "frs"


def base_model_path():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(BASE_MODEL, revision=BASE_REVISION))


if __name__ == "__main__":
    print(base_model_path())
