import os
import re
import select
import sys
import time
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import librosa
import numpy as np
import winsound

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None

from dataset_recordings import metadata_bytes, pending_sentences, prompt_key, read_metadata, sentence_index, split_sentences

# -------- CONFIG --------
REPO_ROOT = Path(__file__).resolve().parent.parent
TEXT_FILE = str(REPO_ROOT / "texts" / "rec0.txt")   # Your input text file
OUTPUT_DIR = str(REPO_ROOT / "data" / "oostfraeisk")  # Where recordings and metadata.csv will be saved
SAMPLE_RATE = 22050                      # Sample rate for recording (Hz)
CHANNELS = 1                             # Mono audio
DEFAULT_SPEAKER_ID = "speaker_2"         # Default speaker ID for metadata_multispeaker.csv
# -------------------------

class RecordingCancelled(Exception):
    """Raised when the user aborts an ongoing take; nothing is saved."""

def flush_keyboard():
    """Discard any keys left over from the previous prompt."""
    if msvcrt is not None:
        while msvcrt.kbhit():
            msvcrt.getwch()

def recording_action():
    """Return 'stop' for Enter, 'cancel' for s/Esc/Ctrl+C, otherwise None."""
    if msvcrt is not None:
        action = None
        while msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):  # special key (arrows, etc.)
                if msvcrt.kbhit():
                    msvcrt.getwch()
            elif key in ("s", "S", "\x1b", "\x03"):
                action = "cancel"
            else:
                # Any regular key (including all Enter variants) saves.
                action = "stop"
        return action
    if sys.stdin.isatty():
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if ready:
            key = sys.stdin.read(1)
            if key in ("s", "S", "\x1b", "\x03"):
                return "cancel"
            return "stop"
    return None

def trim_silence(audio, top_db=35):
    """Trim trailing silence from audio using librosa."""
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed

def play_recording(filepath):
    """Play a recorded WAV so the take can be checked by ear."""
    audio, sample_rate = sf.read(str(filepath), dtype="float32")
    sd.play(audio, sample_rate)
    sd.wait()

def last_recording():
    """Return (utterance_id, wav path) of the newest dataset entry."""
    path = Path(OUTPUT_DIR) / "metadata.csv"
    rows = read_metadata(path) if path.is_file() else {}
    if not rows:
        return None, None
    utterance_id = max(rows, key=sentence_index)
    return utterance_id, Path(OUTPUT_DIR) / "wavs" / f"{utterance_id}.wav"

def play_last_recording():
    """Play the newest recorded take."""
    utterance_id, filepath = last_recording()
    if utterance_id is None:
        print("No recording yet.")
    elif not filepath.is_file():
        print(f"No WAV found for {utterance_id}.")
    else:
        print(f"\nPlaying {utterance_id} ...")
        play_recording(filepath)

def select_input_device():
    """Let the user pick an input device. Returns the device index or None for the system default."""
    devices = sd.query_devices()
    mme_index = next(i for i, api in enumerate(sd.query_hostapis()) if api["name"] == "MME")
    inputs = [(i, d) for i, d in enumerate(devices)
              if d["max_input_channels"] > 0 and d["hostapi"] == mme_index]
    if not inputs:
        raise RuntimeError("No input device found.")

    default_in = sd.default.device[0]
    print("\nAvailable microphones:")
    for i, d in inputs:
        marker = " (default)" if i == default_in else ""
        print(f"  [{i}] {d['name']}{marker}")

    while True:
        choice = input("Microphone number (ENTER for default): ").strip()
        if not choice:
            return None
        if choice.isdigit() and int(choice) in [i for i, _ in inputs]:
            return int(choice)
        print("Invalid choice, please try again.")

def record_sentence(sentence, filename, device=None, repeat_last=None, jump_to=None):
    options = "Enter/p" + ("/r" if repeat_last else "") + ("/j" if jump_to else "") + "/exit"
    utterance_id = Path(filename).stem
    while True:
        while True:
            print(f"\nID {utterance_id}")
            print(f"Please read aloud:\n>>> {sentence}")
            answer = input(f"Record? ({options}): ").strip().lower()
            if answer in ("p", "v", "play", "listen"):
                play_last_recording()
            elif repeat_last is not None and answer in ("r", "redo"):
                repeat_last()
            elif jump_to is not None and (answer in ("j", "jump") or re.fullmatch(r"j\d+", answer)):
                jump_to(answer[1:] or None)
            elif answer in ("exit", "quit", "q"):
                return False
            else:
                break

        try:
            record_audio(sentence, filename, device)
        except RecordingCancelled:
            print("Recording cancelled – nothing saved.")
            continue
        return True

def record_audio(sentence, filename, device=None):
    duration = max(3, len(sentence.split()) // 1.5 + 2)  # rough guess
    total_frames = int(duration * SAMPLE_RATE)
    print(f"Recording... (approx {duration} seconds, Enter = save, s = discard)")
    flush_keyboard()
    winsound.Beep(1000, 500)

    recording = np.zeros((total_frames, CHANNELS), dtype="float32")
    captured = [0]
    statuses = []

    def callback(indata, frames, time_info, status):
        if status:
            statuses.append(str(status))
        start = captured[0]
        if start >= total_frames:
            return
        count = min(frames, total_frames - start)
        recording[start:start + count] = indata[:count]
        captured[0] = start + count

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            device=device,
            dtype="float32",
            callback=callback,
        ) as stream:
            while captured[0] < total_frames:
                action = recording_action()
                if action == "cancel":
                    raise RecordingCancelled
                if action == "stop":
                    break
                time.sleep(0.005)
    except RecordingCancelled:
        raise
    except KeyboardInterrupt:
        raise RecordingCancelled from None

    frames_recorded = captured[0]
    if frames_recorded == 0:
        print("Recording too short – nothing saved.")
        raise RecordingCancelled
    if statuses:
        print(f"Warning: audio input reported an issue ({statuses[0]}).")
    print("Saving...", flush=True)

    # Convert to mono numpy array
    recording = recording[:frames_recorded].flatten()
    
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

def redo_recording(utterance_id, device=None):
    """Re-record one existing dataset entry; the old WAV is restored on abort."""
    path = Path(OUTPUT_DIR) / "metadata.csv"
    rows = read_metadata(path) if path.is_file() else {}
    if utterance_id not in rows:
        print(f"Unknown sentence: {utterance_id}.")
        return
    sentence = rows[utterance_id][-1]
    filepath = Path(OUTPUT_DIR) / "wavs" / f"{utterance_id}.wav"
    previous = filepath.read_bytes() if filepath.is_file() else None
    print(f"\nRedo {utterance_id}: {sentence}")
    try:
        saved = record_sentence(sentence, str(filepath), device)
    except BaseException:
        if previous is not None:
            filepath.write_bytes(previous)
            print(f"\nAborted – restored previous take of {utterance_id}.")
        elif filepath.is_file():
            filepath.unlink()
        raise
    if saved:
        print(f"Saved new take for {utterance_id}.")
    else:
        print(f"\nRedo of {utterance_id} cancelled – previous take kept.")

def repeat_previous_recording(device=None):
    """Re-record the newest dataset entry."""
    path = Path(OUTPUT_DIR) / "metadata.csv"
    rows = read_metadata(path) if path.is_file() else {}
    if not rows:
        print("No recording yet.")
        return
    redo_recording(max(rows, key=sentence_index), device)

def jump_to_recording(number=None, device=None):
    """Re-record a specific sentence; [j] switches target, [b] returns to the current list sentence."""
    path = Path(OUTPUT_DIR) / "metadata.csv"
    while True:
        if number is None:
            number = input("Sentence number ([b] back): ").strip()
        if number.lower() in ("b", "back", ""):
            return
        match = re.fullmatch(r"(?:sentence_)?(\d+)", number)
        if not match:
            print("Invalid sentence number.")
            number = None
            continue

        utterance_id = f"sentence_{int(match.group(1)):04d}"
        rows = read_metadata(path) if path.is_file() else {}
        if utterance_id not in rows:
            print(f"Unknown sentence: {utterance_id}.")
            number = None
            continue

        sentence = rows[utterance_id][-1]
        filepath = Path(OUTPUT_DIR) / "wavs" / f"{utterance_id}.wav"
        previous = filepath.read_bytes() if filepath.is_file() else None

        while True:
            print(f"\nID {utterance_id}")
            print(f"Please read aloud:\n>>> {sentence}")
            answer = input("Record? (Enter/p/j/b/exit): ").strip().lower()
            if answer in ("p", "play"):
                if filepath.is_file():
                    print(f"\nPlaying {utterance_id} ...")
                    play_recording(filepath)
                else:
                    print(f"No WAV found for {utterance_id}.")
            elif answer in ("j", "jump") or re.fullmatch(r"j\d+", answer):
                number = answer[1:] or None
                break
            elif answer in ("b", "back", "exit", "quit", "q"):
                return
            else:
                try:
                    record_audio(sentence, str(filepath), device)
                except RecordingCancelled:
                    print("Recording cancelled – nothing saved.")
                    continue
                except BaseException:
                    if previous is not None:
                        filepath.write_bytes(previous)
                        print(f"\nAborted – restored previous take of {utterance_id}.")
                    elif filepath.is_file():
                        filepath.unlink()
                    raise
                print(f"Saved new take for {utterance_id}.")
                return
        if number is not None:
            continue

def main():
    os.makedirs(os.path.join(OUTPUT_DIR, "wavs"), exist_ok=True)

    # Read input text
    with open(TEXT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    sentences = split_sentences(text)

    device = select_input_device()
    if device is None:
        print("Using default microphone.")
    else:
        print(f"Using microphone [{device}]: {sd.query_devices(device)['name']}")

    speaker_id = input(f"Speaker ID (ENTER for {DEFAULT_SPEAKER_ID}): ").strip() or DEFAULT_SPEAKER_ID
    if speaker_id.isdigit():
        speaker_id = f"speaker_{speaker_id}"

    metadata_path = os.path.join(OUTPUT_DIR, "metadata.csv")
    multispeaker_path = os.path.join(OUTPUT_DIR, "metadata_multispeaker.csv")
    existing_sentences, last_index = load_existing_metadata(metadata_path)

    pending = pending_sentences(text, existing_sentences)
    print(f"Skipping {len(sentences) - len(pending)} already recorded sentences.")
    print("Commands: [Enter] = Record · [p] = Play last · [r] = Redo last · "
          "[j] = Jump to sentence · [exit] = Stop\n")

    with open(metadata_path, "ab") as meta, open(multispeaker_path, "ab") as multi:
        sentence_num = last_index + 1
        for sentence in pending:
            filename = f"sentence_{sentence_num:04d}"
            filepath = os.path.join(OUTPUT_DIR, f"wavs/{filename}.wav")

            # An unmatched WAV may have been copied in before its metadata.
            while os.path.exists(filepath):
                sentence_num += 1
                filename = f"sentence_{sentence_num:04d}"
                filepath = os.path.join(OUTPUT_DIR, f"wavs/{filename}.wav")

            if not record_sentence(
                sentence, filepath, device,
                repeat_last=lambda: repeat_previous_recording(device),
                jump_to=lambda number=None: jump_to_recording(number, device),
            ):
                print("\nStopped.")
                return

            meta.write(metadata_bytes([(filename, sentence, sentence)], "\r\n"))
            meta.flush()
            multi.write(metadata_bytes([(filename, speaker_id, sentence)], "\r\n"))
            multi.flush()
            sentence_num += 1

    print("\n✅ Recording session complete!")
    print(f"Metadata file: {metadata_path}")

if __name__ == "__main__":
    main()
