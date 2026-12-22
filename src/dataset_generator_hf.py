"""Browser recorder for the East Frisian TTS dataset."""

import io
import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing, contextmanager
from itertools import chain
from pathlib import Path

import gradio as gr
import librosa
import numpy as np
import soundfile as sf

from dataset_recordings import (
    DATASET,
    METADATA,
    MULTISPEAKER,
    SAMPLE_RATE,
    SPEAKER_IDS,
    metadata_bytes,
    pending_sentences,
    prompt_key,
    read_metadata,
    sentence_index,
    split_sentences,
)

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE.parent) if (p / "texts").is_dir()), HERE)
TEXT_FILE = ROOT / "texts" / "rec0.txt"
SPACE_METADATA = ROOT / "data" / METADATA
METADATA_FILE = SPACE_METADATA if SPACE_METADATA.is_file() else DATASET / METADATA
RECORDINGS_DIR = Path(os.environ.get("RECORDER_DATA_DIR", ROOT / "recorder_data"))
ALL_RECORDED = "All sentences have been recorded!"


@contextmanager
def recording_db():
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(RECORDINGS_DIR / "recordings.sqlite3", timeout=15)) as db:
        with db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS recordings (
                    number INTEGER PRIMARY KEY,
                    prompt TEXT NOT NULL UNIQUE,
                    text TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    audio BLOB NOT NULL
                )"""
            )
            yield db


def load_prompts():
    prompts = {}
    for text in split_sentences(TEXT_FILE.read_text(encoding="utf-8-sig")):
        prompts.setdefault(prompt_key(text), text)
    return prompts


def recorded_prompts(metadata):
    return {prompt_key(text) for fields in metadata.values() for text in fields}


def progress(skipped=None):
    text = TEXT_FILE.read_text(encoding="utf-8-sig")
    prompts = load_prompts()
    baseline = recorded_prompts(read_metadata(METADATA_FILE))
    with recording_db() as db:
        saved = {prompt for (prompt,) in db.execute("SELECT prompt FROM recordings")}
    available = pending_sentences(text, baseline)
    available_keys = {prompt_key(prompt) for prompt in available}
    remaining = [prompt for prompt in available if prompt_key(prompt) not in saved]
    skipped = set(skipped or [])
    pending = [prompt for prompt in remaining if prompt_key(prompt) not in skipped]
    status = (
        f"**{len(prompts)}** prompts  \n"
        f"**{len(prompts.keys() - available_keys)}** already in the dataset  \n"
        f"**{len(saved)}** recordings available in the ZIP  \n"
        f"**{len(remaining)}** still to record"
    )
    if pending:
        return pending[0], f"({len(pending)} prompts available)", status
    return ALL_RECORDED if not remaining else "No unskipped prompts.", "", status


def prepare_audio(audio):
    rate, samples = audio
    samples = np.asarray(samples)
    if rate <= 0 or samples.ndim not in (1, 2) or not samples.size:
        raise ValueError("Record some audio before saving.")
    if np.issubdtype(samples.dtype, np.signedinteger):
        samples = samples.astype(np.float32) / -np.iinfo(samples.dtype).min
    else:
        samples = samples.astype(np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("The recording is silent or invalid. Please try again.")
    if rate != SAMPLE_RATE:
        samples = librosa.resample(samples, orig_sr=rate, target_sr=SAMPLE_RATE)
    _, (start, end) = librosa.effects.trim(samples, top_db=35)
    end += int(0.2 * SAMPLE_RATE)
    buffer = io.BytesIO()
    sf.write(buffer, samples[start:end], SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def store_recording(audio, text, speaker):
    with recording_db() as db:
        db.execute("BEGIN IMMEDIATE")
        metadata = read_metadata(METADATA_FILE)
        key = prompt_key(text)
        if key in recorded_prompts(metadata) or db.execute(
            "SELECT 1 FROM recordings WHERE prompt = ?", (key,)
        ).fetchone():
            return None
        baseline_number = max(map(sentence_index, metadata), default=0)
        (saved_number,) = db.execute("SELECT COALESCE(MAX(number), 0) FROM recordings").fetchone()
        number = max(baseline_number, saved_number) + 1
        db.execute(
            "INSERT INTO recordings VALUES (?, ?, ?, ?, ?)",
            (number, key, text, speaker, audio),
        )
        return f"sentence_{number:04d}"


def save_recording(audio, sentence_text, speaker_id, skipped):
    unchanged = (gr.skip(), gr.skip(), gr.skip(), gr.skip())
    if audio is None:
        return "Record some audio before saving.", *unchanged
    prompts = load_prompts()
    if (not sentence_text or prompts.get(prompt_key(sentence_text)) != sentence_text
            or speaker_id not in SPEAKER_IDS):
        return "Select a valid prompt and speaker.", *unchanged
    try:
        filename = store_recording(prepare_audio(audio), sentence_text, speaker_id)
    except ValueError as error:
        return str(error), *unchanged

    if filename is None:
        message = "This prompt already has a recording. Load the next prompt to continue."
        return message, gr.skip(), gr.skip(), progress(skipped)[2], gr.skip()
    return f"Saved {filename}.wav for {speaker_id}", *progress(skipped), None


def download_new_recordings():
    with recording_db() as db:
        rows = db.execute("SELECT number, text, speaker, audio FROM recordings ORDER BY number")
        first = rows.fetchone()
        if first is None:
            return None

        with tempfile.NamedTemporaryFile(prefix="east-frisian-", suffix=".zip", delete=False) as out:
            path = Path(out.name)
            try:
                with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
                    single = []
                    multi = []
                    for number, text, speaker, audio in chain((first,), rows):
                        utterance_id = f"sentence_{number:04d}"
                        single.append((utterance_id, text, text))
                        multi.append((utterance_id, speaker, text))
                        archive.writestr(f"new_recordings/wavs/{utterance_id}.wav", audio)
                    archive.writestr(f"new_recordings/{METADATA}", metadata_bytes(single))
                    archive.writestr(f"new_recordings/{MULTISPEAKER}", metadata_bytes(multi))
            except Exception:
                out.close()
                path.unlink()
                raise
    return str(path)


def build_ui():
    with gr.Blocks(title="East Frisian TTS Dataset Recorder") as demo:
        gr.Markdown(
            "# East Frisian TTS Dataset Recorder\n"
            "Export your recordings after each session, before the Space restarts."
        )
        status = gr.Markdown()
        speaker = gr.Dropdown(SPEAKER_IDS, value=SPEAKER_IDS[0], label="Speaker ID")
        with gr.Row():
            with gr.Column():
                sentence = gr.Textbox(label="Read aloud", interactive=False, lines=3)
                remaining = gr.Textbox(label="Available prompts", interactive=False)
            audio = gr.Audio(sources=["microphone"], type="numpy", label="Recording")
        with gr.Row():
            save = gr.Button("Save recording", variant="primary")
            skip = gr.Button("Skip sentence")
            reload = gr.Button("Load next sentence")
        message = gr.Textbox(label="Status", interactive=False)
        skipped = gr.State([])
        download = gr.Button("Download new recordings (ZIP)")
        file = gr.File(label="Download")

        outputs = [sentence, remaining, status, audio]

        def load_next(skipped_prompts):
            return *progress(skipped_prompts), None, ""

        def skip_prompt(text, skipped_prompts):
            if text:
                skipped_prompts = [*skipped_prompts, prompt_key(text)]
            return *load_next(skipped_prompts), skipped_prompts

        reload.click(load_next, [skipped], [*outputs, message])
        demo.load(load_next, [skipped], [*outputs, message])
        skip.click(skip_prompt, [sentence, skipped], [*outputs, message, skipped])
        save.click(save_recording, [audio, sentence, speaker, skipped], [message, *outputs])
        download.click(download_new_recordings, outputs=file)

    return demo


if __name__ == "__main__":
    build_ui().launch()
