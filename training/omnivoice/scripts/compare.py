"""Render matched Piper, base OmniVoice, and LoRA samples in a listening page."""

import argparse
import gc
import json
import shutil
import wave
from html import escape
from pathlib import Path

from paths import ADAPTER, CORPUS, LANGUAGE_ID, MANIFESTS, PIPER_MODEL, REFERENCES, RUN


def read_rows(split):
    return [json.loads(line) for line in (MANIFESTS / f"{split}.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()]


def listening_items(reference_dir):
    train = read_rows("train")
    test = read_rows("test")
    synthetic = json.loads((reference_dir / "transcripts.json").read_text(encoding="utf-8"))
    refs = {name: (reference_dir / f"{name}.wav", text) for name, text in synthetic.items()}
    targets = []
    for speaker in sorted({row["speaker"] for row in train}):
        clips = [row for row in train if row["speaker"] == speaker
                 and 3 <= row["duration"] <= 10 and row["edge_db"] <= -10]
        ref = min(clips, key=lambda row: abs(row["duration"] - 6))
        refs[speaker] = (Path(ref["audio_path"]), ref["text"])
        targets.extend([row for row in reversed(test) if row["speaker"] == speaker][:3])
    return refs, targets


def render_piper(targets, output):
    from piper import PiperVoice

    piper = PiperVoice.load(PIPER_MODEL, config_path=PIPER_MODEL.with_suffix(".onnx.json"))
    for target in targets:
        with wave.open(str(output / f"{target['id']}-piper.wav"), "wb") as wav:
            piper.synthesize_wav(target["text"], wav)


def render_omnivoice(adapter, name, language, refs, targets, output):
    import soundfile as sf
    import torch

    from model import BEST_GEN, load_model

    model = load_model(adapter)
    with torch.inference_mode():
        for voice, (path, transcript) in refs.items():
            print(f"Rendering {name} with {voice}")
            torch.manual_seed(0)
            prompt = model.create_voice_clone_prompt(ref_audio=str(path), ref_text=transcript)
            audio = model.generate(
                text=[target["text"] for target in targets],
                language=[language] * len(targets),
                voice_clone_prompt=[prompt] * len(targets),
                **BEST_GEN,
            )
            for target, wav in zip(targets, audio, strict=True):
                sf.write(output / f"{target['id']}-{name}-{voice}.wav", wav, model.sampling_rate)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def write_index(output, refs, targets, base_language):
    def player(filename):
        return f'<audio controls preload="none" src="{escape(filename)}"></audio>'

    lines = [
        '<!doctype html><meta charset="utf-8"><title>East Frisian TTS comparison</title>',
        '<style>body{font:16px system-ui;margin:2rem}th,td{text-align:left;padding:.3rem .6rem}'
        'audio{width:16rem}section{margin-bottom:2rem}</style>',
        '<h1>East Frisian TTS comparison</h1>',
        f'<p>Base language hint: {escape(base_language or "none")}.</p>',
        '<h2>Reference voices</h2>',
    ]
    for name, (_, transcript) in refs.items():
        lines.append(f'<p><strong>{escape(name)}</strong> {escape(transcript)}<br>'
                     f'{player(f"reference-{name}.wav")}</p>')
    for target in targets:
        clip = target["id"]
        lines.extend([
            f'<section><h2>{escape(clip)}</h2><p>{escape(target["text"])}</p>',
            '<table><tr><th>Native recording</th><th>Piper</th></tr>',
            f'<tr><td>{player(f"{clip}-original.wav")}</td><td>{player(f"{clip}-piper.wav")}</td></tr>',
            '</table><table><tr><th>Reference</th><th>Base OmniVoice</th><th>East Frisian LoRA</th></tr>',
        ])
        for name in refs:
            lines.append(f'<tr><th>{escape(name)}</th><td>{player(f"{clip}-base-{name}.wav")}</td>'
                         f'<td>{player(f"{clip}-lora-{name}.wav")}</td></tr>')
        lines.append('</table></section>')
    (output / "index.html").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--output", type=Path, default=RUN / "comparison")
    parser.add_argument("--reference-dir", type=Path, default=REFERENCES)
    parser.add_argument("--base-language", default="de", choices=("de", "nl", "fy", "none"))
    args = parser.parse_args()
    base_language = None if args.base_language == "none" else args.base_language

    refs, targets = listening_items(args.reference_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (path, _) in refs.items():
        shutil.copyfile(path, args.output / f"reference-{name}.wav")
    for target in targets:
        filename = f"{target['id']}.wav"
        shutil.copyfile(CORPUS / "wavs" / filename, args.output / f"{target['id']}-original.wav")
    render_piper(targets, args.output)
    render_omnivoice(None, "base", base_language, refs, targets, args.output)
    render_omnivoice(args.adapter, "lora", LANGUAGE_ID, refs, targets, args.output)
    write_index(args.output, refs, targets, base_language)


if __name__ == "__main__":
    main()
