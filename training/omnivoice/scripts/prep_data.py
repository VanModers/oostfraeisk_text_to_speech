"""Prepare East Frisian WAVs at 24 kHz and write the split manifest."""

import argparse
import json
import os
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from paths import ALL_MANIFEST as MANIFEST, CORPUS, PREPARED as OUT_AUDIO, REPO
from textnorm import normalize

sys.path.insert(0, str(REPO / "src"))
from dataset_recordings import MULTISPEAKER, SPEAKER_IDS, read_dataset, read_metadata, sentence_index, wav_paths

SR = 24000
HELD_OUT_PER_SPEAKER = 25


# ---------------------------------------------------------------- audio

def trim_bounds(y16):
    """Speech start/end (samples @16k) via frame energy; ignores short clicks."""
    hop, win = 160, 400
    rms = librosa.feature.rms(y=y16, frame_length=win, hop_length=hop, center=True)[0]
    db = 20 * np.log10(rms + 1e-9)
    # Estimate the floor from non-silent frames only.
    live = db[db > -90]
    if len(live) < 10:
        return None
    floor, peak = np.percentile(live, 10), np.percentile(live, 95)
    thr = max(peak - 30.0, floor + 6.0)
    active = db > thr
    # keep only runs of >= 5 frames (50 ms) so mouse clicks don't count as speech
    runs, start = [], None
    for i, a in enumerate(np.append(active, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            if i - start >= 5:
                runs.append((start, i))
            start = None
    if not runs:
        return None
    return runs[0][0] * hop, runs[-1][1] * hop, db, thr, floor, peak


def process(job):
    src, dst = job["src"], Path(job["dst"])
    try:
        y, sr = librosa.load(src, sr=None, mono=True)
    except Exception as e:  # noqa: BLE001
        return {"id": job["id"], "error": f"load: {e}"}
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type="soxr_hq")
    b = trim_bounds(y16)
    if b is None:
        return {"id": job["id"], "error": "no speech"}
    s16, e16, db, thr, floor, peak_db = b
    pad = int(0.15 * 16000)
    s16, e16 = max(0, s16 - pad), min(len(y16), e16 + pad)
    s, e = int(s16 * sr / 16000), int(e16 * sr / 16000)

    seg = librosa.resample(y[s:e], orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    speech_db = 20 * np.log10(np.sqrt(np.mean(10 ** (db[db > thr] / 10))) + 1e-9)
    gain = 10 ** ((-20.0 - speech_db) / 20)
    seg = seg * gain
    peak = np.abs(seg).max()
    if peak > 0.98:
        seg = seg * (0.98 / peak)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, seg, SR, subtype="PCM_16")

    dur = len(seg) / SR
    n = int(0.05 * SR)
    lvl = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
    edge = lambda x: round(float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) - lvl), 1)
    return {
        "id": job["id"], "audio_path": str(dst),
        "raw_duration": round(len(y) / sr, 3), "duration": round(dur, 3),
        "lead_s": round(s / sr, 3), "trail_s": round((len(y) - e) / sr, 3),
        "speech_db": round(float(speech_db), 2), "snr_db": round(float(peak_db - floor), 2),
        "edge_start_db": edge(seg[:n]), "edge_end_db": edge(seg[-n:]),
        "clip_frac": round(float(np.mean(np.abs(y) > 0.99)), 5),
        "cps": round(len(job["text"].replace(" ", "")) / max(dur - 0.3, 0.3), 2),
    }


# ---------------------------------------------------------------- metadata

def audio_jobs(multi, wavs, prefix=""):
    return [{
        "id": prefix + utterance_id, "speaker": speaker, "raw_text": text, "text": normalize(text),
        "src": str(wavs[utterance_id]), "dst": str(OUT_AUDIO / f"{prefix}{utterance_id}.wav"),
    } for utterance_id, (speaker, text) in multi.items()]


def corpus_records():
    _, multi, wavs = read_dataset(CORPUS)
    return audio_jobs(multi, wavs)


def extra_records(directory):
    multi = read_metadata(directory / MULTISPEAKER)
    wavs = wav_paths(directory)
    if not multi or multi.keys() != wavs.keys():
        raise ValueError(f"{directory}: extra metadata and WAVs must have the same nonempty set of IDs")
    if any(speaker not in SPEAKER_IDS for speaker, _ in multi.values()):
        raise ValueError(f"{directory}: use the existing speaker IDs {', '.join(SPEAKER_IDS)}")
    return audio_jobs(multi, wavs, prefix="extra_")


def split_key(text):
    return re.sub(r"[\W_]+", " ", text).strip()


def assign_splits(rows):
    # Group repeated text across speakers, including punctuation-only variants.
    keys = {row["id"]: split_key(row["text"]) for row in rows}
    latest = sorted(rows, key=lambda row: sentence_index(row["id"]), reverse=True)
    shuffled = latest.copy()
    random.Random(1234).shuffle(shuffled)
    splits = {}
    for split, candidates in (("test", latest), ("dev", shuffled)):
        for speaker in sorted({row["speaker"] for row in rows}):
            held_out = 0
            for row in candidates:
                key = keys[row["id"]]
                if row["speaker"] != speaker or key in splits or not 2 <= row["duration"] <= 15:
                    continue
                splits[key] = split
                held_out += 1
                if held_out == HELD_OUT_PER_SPEAKER:
                    break
            if held_out < HELD_OUT_PER_SPEAKER:
                raise ValueError(f"Too few clips for {split} split of {speaker}")
    for row in rows:
        row["split"] = splits.get(keys[row["id"]], "train")


def append_training_extras(rows, extras, feats):
    from compare_pronunciation import CASES

    held_out = {split_key(row["text"]) for row in rows if row["split"] != "train"}
    held_out.update(split_key(normalize(text)) for _, _, text in CASES)
    for row in extras:
        if split_key(row["text"]) in held_out:
            raise ValueError(f"{row['id']}: extra transcript matches a listening or held-out sentence")
        result = feats[row["id"]]
        if "error" in result:
            raise ValueError(f"{row['id']}: {result['error']}")
        if not 1 <= result["duration"] <= 20:
            raise ValueError(f"{row['id']}: expected 1–20 seconds after trimming")
        rows.append({k: v for k, v in row.items() if k not in ("src", "dst")} | result | {"split": "train"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-recordings", type=Path, help="directory of native WAVs and multispeaker metadata")
    args = parser.parse_args()
    recs = corpus_records()
    extras = extra_records(args.extra_recordings) if args.extra_recordings else []
    workers = min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    with Pool(workers) as pool:
        feats = {f["id"]: f for f in pool.imap_unordered(process, recs + extras, chunksize=32)}

    rows = []
    for row in recs:
        result = feats[row["id"]]
        if "error" in result:
            print(f"{row['id']}: {result['error']}")
            continue
        rows.append({k: v for k, v in row.items() if k not in ("src", "dst")} | result)
    assign_splits(rows)
    errors = len(recs) - len(rows)
    if extras:
        append_training_extras(rows, extras, feats)
        print(f"Added {len(extras)} native recordings to the training split")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {MANIFEST}: {len(rows)} clips, {errors} errors")


if __name__ == "__main__":
    main()
