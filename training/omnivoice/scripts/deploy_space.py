"""Stage or upload the OmniVoice Space without touching its adapter or native reference."""

import argparse
import shutil
from pathlib import Path

from paths import REPO, ROOT

SPACE_ID = "VanModers114/East-Frisian-TTS-Test"
SPACE_ROOT = ROOT / "space"


def space_files():
    return {
        "app.py": SPACE_ROOT / "app.py",
        "README.md": SPACE_ROOT / "README.md",
        "requirements.txt": SPACE_ROOT / "requirements.txt",
        "audio_provenance.py": REPO / "src" / "audio_provenance.py",
        "model.py": ROOT / "scripts/model.py",
        "model_spec.py": ROOT / "scripts/model_spec.py",
        "spoken_text.py": ROOT / "scripts/spoken_text.py",
        "textnorm.py": ROOT / "scripts/textnorm.py",
        **{
            f"voices/{voice}.{ext}": SPACE_ROOT / f"voices/{voice}.{ext}"
            for voice in ("female", "male") for ext in ("wav", "pt", "json")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--stage", type=Path, help="write files for overlaying on a Space checkout")
    actions.add_argument("--upload", action="store_true", help="commit the files directly to the live Space")
    parser.add_argument("--parent", help="expected current Space commit for an upload")
    parser.add_argument("--message", default="Update East Frisian OmniVoice Space", help="Space commit message")
    args = parser.parse_args()
    files = space_files()
    for source in files.values():
        if not source.is_file():
            parser.error(f"Missing source: {source}")

    if args.stage:
        for name, source in files.items():
            destination = args.stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    parent = args.parent or api.space_info(SPACE_ID).sha
    commit = api.create_commit(
        repo_id=SPACE_ID,
        repo_type="space",
        parent_commit=parent,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=source) for name, source in files.items()],
        commit_message=args.message,
    )
    print(commit.commit_url)


if __name__ == "__main__":
    main()
