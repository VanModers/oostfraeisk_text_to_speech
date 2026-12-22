"""Metadata helpers and a collision-safe importer for recorder exports."""

import argparse
import csv
import hashlib
import io
import re
import tempfile
import unicodedata
import wave
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from zipfile import Path as ZipPath, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE.parent) if (p / "data").is_dir()), HERE)
DATASET = ROOT / "data" / "oostfraeisk"
METADATA = "metadata.csv"
MULTISPEAKER = "metadata_multispeaker.csv"
SAMPLE_RATE = 22050
SPEAKER_IDS = ("speaker_1", "speaker_2")


@dataclass(frozen=True)
class ImportEntry:
    source_id: str
    target_id: str
    source_path: Path | ZipPath
    digest: bytes
    single_fields: tuple[str, str]
    multi_fields: tuple[str, str]


def sentence_index(utterance_id):
    match = re.fullmatch(r"sentence_(\d+)", utterance_id)
    if not match:
        raise ValueError(f"Invalid recording ID: {utterance_id!r}")
    return int(match[1])


def read_metadata(path, *, literal_quotes_for=()):
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        if line.partition("|")[0] in literal_quotes_for:
            row = line.split("|")
        else:
            try:
                row = next(csv.reader([line], delimiter="|", strict=True))
            except csv.Error:
                # Older recorders wrote literal quotes, e.g. "Jingle Bells", ... .
                row = line.split("|")
        if len(row) != 3 or any(not field.strip() for field in row):
            raise ValueError(f"{path}:{number}: expected three nonempty fields")
        utterance_id, *fields = row
        sentence_index(utterance_id)
        if utterance_id in rows:
            raise ValueError(f"{path}:{number}: duplicate recording ID {utterance_id}")
        rows[utterance_id] = tuple(fields)
    return rows


def metadata_bytes(rows, line_ending="\n"):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, delimiter="|", lineterminator=line_ending).writerows(rows)
    return buffer.getvalue().encode("utf-8")


def prompt_key(text):
    return unicodedata.normalize("NFC", " ".join(text.split()))


_SENTENCE_END = re.compile(r"[.!?]+[\"'”’]*")
_DIALOGUE_SEPARATOR = re.compile(r'(?<=")\s+[-–—]\s+(?=")')
_OPENING_CHARS = "\"'„“"
_DASH_CHARS = "-\u2013\u2014"


def _split_plain_sentences(text):
    units = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
        whitespace = re.match(r"\s+", text[end:])
        if not whitespace:
            continue
        next_pos = end + whitespace.end()
        if next_pos >= len(text):
            continue
        next_char = text[next_pos]
        if next_char.isupper() or next_char in _OPENING_CHARS or next_char in _DASH_CHARS:
            units.append(text[start:end].strip())
            start = next_pos
    if start < len(text):
        units.append(text[start:].strip())
    return [unit for unit in units if unit]


def _split_dialogue_turn(turn):
    turn = turn.strip()
    if len(turn) >= 2 and turn[0] == '"' and turn[-1] == '"':
        parts = _split_plain_sentences(turn[1:-1])
        if len(parts) > 1:
            return [f'"{part}"' for part in parts]
    return _split_plain_sentences(turn)


def _split_line_sentences(line):
    line = line.strip()
    if _DIALOGUE_SEPARATOR.search(line):
        prompts = []
        for turn in _DIALOGUE_SEPARATOR.split(line):
            if turn.strip():
                prompts.extend(_split_dialogue_turn(turn))
        return prompts
    return _split_plain_sentences(line)


def _legacy_prompts(line, max_words=25):
    line = line.strip()
    words = line.split()
    if not words:
        return []
    if len(words) > max_words:
        return [
            " ".join(words[start:start + max_words])
            for start in range(0, len(words), max_words)
        ]
    return [line]


def split_sentences(text):
    prompts = []
    for line in text.splitlines():
        if line.strip():
            prompts.extend(_split_line_sentences(line))
    return prompts


def pending_sentences(text, recorded):
    """Return deduplicated unrecorded sentence prompts in file order.

    Lines whose legacy 25-word chunks are all present in the metadata are
    treated as already recorded so existing recordings are still skipped.
    """
    recorded = {prompt_key(key) for key in recorded}
    seen = set(recorded)
    prompts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if all(prompt_key(prompt) in recorded for prompt in _legacy_prompts(line)):
            continue
        for prompt in _split_line_sentences(line):
            key = prompt_key(prompt)
            if key in seen:
                continue
            seen.add(key)
            prompts.append(prompt)
    return prompts


def validate_pair(single, multi):
    for utterance_id, (speaker, text) in multi.items():
        if speaker not in SPEAKER_IDS:
            raise ValueError(f"{utterance_id}: unknown speaker {speaker!r}")
        if utterance_id not in single or single[utterance_id][-1] != text:
            raise ValueError(f"{utterance_id}: transcript differs between metadata files")


def wav_paths(root):
    paths = {}
    for path in (root / "wavs").iterdir():
        if path.is_file() and path.name.lower().endswith(".wav"):
            utterance_id = path.name[:-4]
            sentence_index(utterance_id)
            if utterance_id in paths:
                raise ValueError(f"{root}: duplicate WAV for {utterance_id}")
            paths[utterance_id] = path
    return paths


def validate_wav(audio, name):
    with wave.open(io.BytesIO(audio)) as recording:
        frames = recording.getnframes()
        if (recording.getnchannels(), recording.getframerate(), recording.getsampwidth()) != (
            1, SAMPLE_RATE, 2
        ):
            raise ValueError(f"{name}: expected mono 22,050 Hz 16-bit PCM")
        if not frames or len(recording.readframes(frames)) != frames * 2:
            raise ValueError(f"{name}: empty or truncated WAV")


def read_dataset(dataset, *, allow_unmatched_wavs=False):
    single = read_metadata(dataset / METADATA)
    multi = read_metadata(dataset / MULTISPEAKER)
    if list(single) != list(multi):
        raise ValueError("Dataset metadata files must contain the same IDs in the same order")
    validate_pair(single, multi)
    existing_wavs = wav_paths(dataset)
    if missing := single.keys() - existing_wavs.keys():
        raise ValueError(f"Dataset is missing audio for {', '.join(sorted(missing))}")
    if not allow_unmatched_wavs and (extra := existing_wavs.keys() - single.keys()):
        raise ValueError(f"Unmatched WAVs in dataset: {', '.join(sorted(extra))}")
    return single, multi, existing_wavs


def plan_import(source, dataset):
    single, multi, existing_wavs = read_dataset(dataset, allow_unmatched_wavs=True)
    incoming_single = read_metadata(source / METADATA)
    incoming_wavs = wav_paths(source)
    legacy = bool(incoming_single.keys() - incoming_wavs.keys())
    if legacy:
        # Old ZIPs included the baseline and used unescaped text for new rows.
        incoming_single = read_metadata(source / METADATA, literal_quotes_for=incoming_wavs)
    incoming_multi = read_metadata(
        source / MULTISPEAKER, literal_quotes_for=incoming_wavs if legacy else ()
    )
    if not incoming_wavs or incoming_multi.keys() != incoming_wavs.keys():
        raise ValueError("Export WAVs and speaker metadata must contain the same nonempty set of IDs")
    validate_pair(incoming_single, incoming_multi)

    last_index = max(map(sentence_index, existing_wavs.keys() | incoming_wavs.keys()))
    orphans = existing_wavs.keys() - single.keys()
    by_metadata = defaultdict(list)
    for utterance_id in single:
        by_metadata[single[utterance_id], multi[utterance_id]].append(utterance_id)
    orphan_hashes = defaultdict(list)
    for utterance_id in sorted(orphans):
        digest = hashlib.sha256(existing_wavs[utterance_id].read_bytes()).digest()
        orphan_hashes[digest].append(utterance_id)

    additions = []
    already_imported = 0
    for source_id in sorted(incoming_wavs, key=sentence_index):
        path = incoming_wavs[source_id]
        audio = path.read_bytes()
        validate_wav(audio, path.name)
        single_fields = incoming_single[source_id]
        multi_fields = incoming_multi[source_id]
        candidates = by_metadata[single_fields, multi_fields]
        if any(existing_wavs[candidate].read_bytes() == audio for candidate in candidates):
            already_imported += 1
            continue

        digest = hashlib.sha256(audio).digest()
        target_id = source_id
        if source_id in existing_wavs:
            matches = orphan_hashes[digest]
            if source_id in matches:
                target_id = source_id
            elif matches:
                target_id = matches[0]
            else:
                last_index += 1
                target_id = f"sentence_{last_index:04d}"
            if target_id in orphans:
                matches.remove(target_id)
                orphans.remove(target_id)
        additions.append(ImportEntry(source_id, target_id, path, digest, single_fields, multi_fields))

    if orphans:
        raise ValueError(f"Unmatched WAVs in dataset: {', '.join(sorted(orphans))}")
    return additions, already_imported


def stage_bytes(target, data, stack):
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".recording-", delete=False) as out:
        path = Path(out.name)
        stack.callback(path.unlink, missing_ok=True)
        out.write(data)
    return path


def apply_import(dataset, additions):
    with ExitStack() as stack:
        staged = {}
        backups = {}
        additions = sorted(additions, key=lambda entry: sentence_index(entry.target_id))
        manifests = {
            METADATA: [(entry.target_id, *entry.single_fields) for entry in additions],
            MULTISPEAKER: [(entry.target_id, *entry.multi_fields) for entry in additions],
        }
        for filename, rows in manifests.items():
            target = dataset / filename
            old = target.read_bytes()
            backups[target] = stage_bytes(target, old, stack)
            ending = "\r\n" if b"\r\n" in old else "\n"
            prefix = old if not old or old.endswith(b"\n") else old + ending.encode()
            staged[target] = stage_bytes(target, prefix + metadata_bytes(rows, ending), stack)

        for entry in additions:
            audio = entry.source_path.read_bytes()
            if hashlib.sha256(audio).digest() != entry.digest:
                raise ValueError(f"Export changed during import: {entry.source_path}")
            target = dataset / "wavs" / f"{entry.target_id}.wav"
            if target.is_file() and target.read_bytes() == audio:
                continue
            staged_wav = stage_bytes(target, audio, stack)
            target.hardlink_to(staged_wav)
            staged_wav.unlink()

        replaced = []
        try:
            for target, pending in staged.items():
                pending.replace(target)
                replaced.append(target)
        except OSError:
            for target in replaced:
                backups[target].replace(target)
            raise


def import_recordings(source, dataset=DATASET, *, apply=False):
    """Read a Space ZIP or the extracted new_recordings directory."""
    with ExitStack() as stack:
        if source.is_file():
            archive = stack.enter_context(ZipFile(source))
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Export ZIP contains duplicate entries")
            source = ZipPath(archive, "new_recordings/")
        lock = dataset / ".recording-import.lock"
        if apply:
            with lock.open("x"):
                pass
            stack.callback(lock.unlink)
        additions, already_imported = plan_import(source, dataset)
        if apply and additions:
            apply_import(dataset, additions)
    return [(entry.source_id, entry.target_id) for entry in additions], already_imported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="ZIP or extracted new_recordings directory")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--apply", action="store_true", help="Write the planned merge")
    args = parser.parse_args()
    changes, existing = import_recordings(args.export, args.dataset, apply=args.apply)
    for old, new in changes:
        if old != new:
            print(f"{old}.wav -> {new}.wav")
    action = "Imported" if args.apply else "Ready to import"
    print(f"{action}: {len(changes)}. Already imported: {existing}.")


if __name__ == "__main__":
    main()
