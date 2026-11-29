import os
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import librosa
import numpy as np
import winsound

from dataset_recordings import metadata_bytes, prompt_key, read_metadata, sentence_index, split_sentences

# -------- CONFIG --------
TEXT_FILE = "texts/rec0.txt"   # Your input text file
OUTPUT_DIR = "data/oostfraeisk"                # Where recordings and metadata.csv will be saved
SAMPLE_RATE = 22050                      # Sample rate for recording (Hz)
CHANNELS = 1                             # Mono audio
DEFAULT_SPEAKER_ID = "speaker_2"         # Standard-Sprecher-ID für metadata_multispeaker.csv
# -------------------------

def trim_silence(audio, top_db=35):
    """Trim trailing silence from audio using librosa."""
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed

def select_input_device():
    """Let the user pick an input device. Returns the device index or None for the system default."""
    devices = sd.query_devices()
    mme_index = next(i for i, api in enumerate(sd.query_hostapis()) if api["name"] == "MME")
    inputs = [(i, d) for i, d in enumerate(devices)
              if d["max_input_channels"] > 0 and d["hostapi"] == mme_index]
    if not inputs:
        raise RuntimeError("Kein Aufnahmegerät gefunden.")

    default_in = sd.default.device[0]
    print("\nVerfügbare Mikrofone:")
    for i, d in inputs:
        marker = " (Standard)" if i == default_in else ""
        print(f"  [{i}] {d['name']}{marker}")

    while True:
        choice = input("Mikrofon-Nummer eingeben (ENTER für Standard): ").strip()
        if not choice:
            return None
        if choice.isdigit() and int(choice) in [i for i, _ in inputs]:
            return int(choice)
        print("Ungültige Auswahl, bitte erneut versuchen.")

def record_sentence(sentence, filename, device=None):
    print(f"\nPlease read aloud:\n>>> {sentence}")
    input("Press ENTER when ready to record...")
    
    duration = max(3, len(sentence.split()) // 1.5 + 2)  # rough guess
    print(f"Recording... (approx {duration} seconds)")
    winsound.Beep(1000,500)
    recording = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, device=device)
    sd.wait()  # Wait until recording is finished
    
    # Convert to mono numpy array
    recording = recording.flatten()
    
    # Trim silence
    recording = trim_silence(recording)
    
    # Save file
    sf.write(filename, recording, SAMPLE_RATE)
    print(f"Saved recording: {filename}")

def load_existing_metadata(metadata_path):
    """Load sentences and last index from metadata.csv if it exists."""
    path = Path(metadata_path)
    rows = read_metadata(path) if path.is_file() else {}
    sentences = {prompt_key(text) for fields in rows.values() for text in fields}
    return sentences, max(map(sentence_index, rows), default=0)

def main():
    os.makedirs(os.path.join(OUTPUT_DIR, "wavs"), exist_ok=True)

    # Read input text
    with open(TEXT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    sentences = split_sentences(text)

    device = select_input_device()
    if device is None:
        print("Verwende Standard-Mikrofon.")
    else:
        print(f"Verwende Mikrofon [{device}]: {sd.query_devices(device)['name']}")

    speaker_id = input(f"Sprecher-ID eingeben (ENTER für {DEFAULT_SPEAKER_ID}): ").strip() or DEFAULT_SPEAKER_ID
    if speaker_id.isdigit():
        speaker_id = f"speaker_{speaker_id}"

    metadata_path = os.path.join(OUTPUT_DIR, "metadata.csv")
    multispeaker_path = os.path.join(OUTPUT_DIR, "metadata_multispeaker.csv")
    existing_sentences, last_index = load_existing_metadata(metadata_path)

    with open(metadata_path, "ab") as meta, open(multispeaker_path, "ab") as multi:
        sentence_num = last_index + 1
        for sentence in sentences:
            key = prompt_key(sentence)
            if key in existing_sentences:
                print(f"Skipping already in metadata: {sentence}")
                continue

            filename = f"sentence_{sentence_num:04d}"
            filepath = os.path.join(OUTPUT_DIR, f"wavs/{filename}.wav")

            # An unmatched WAV may have been copied in before its metadata.
            while os.path.exists(filepath):
                sentence_num += 1
                filename = f"sentence_{sentence_num:04d}"
                filepath = os.path.join(OUTPUT_DIR, f"wavs/{filename}.wav")

            record_sentence(sentence, filepath, device)
            meta.write(metadata_bytes([(filename, sentence, sentence)], "\r\n"))
            meta.flush()
            multi.write(metadata_bytes([(filename, speaker_id, sentence)], "\r\n"))
            multi.flush()
            existing_sentences.add(key)
            sentence_num += 1

    print("\n✅ Recording session complete!")
    print(f"Metadata file: {metadata_path}")

if __name__ == "__main__":
    main()
