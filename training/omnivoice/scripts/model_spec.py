"""Checkpoint and language shared by training and the Space."""

from pathlib import Path

BASE_MODEL = "k2-fsa/OmniVoice"
BASE_REVISION = "c5fdb5ccb189668d56333f77ba2629f4cd7535f4"
LANGUAGE_ID = "frs"


def base_model_path():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(BASE_MODEL, revision=BASE_REVISION))
