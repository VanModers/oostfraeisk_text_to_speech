"""Shared locations for the East Frisian OmniVoice recipe."""

import os
from pathlib import Path

from model_spec import BASE_REVISION, LANGUAGE_ID, base_model_path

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

if __name__ == "__main__":
    print(base_model_path())
