"""Synthesize East Frisian speech with voice cloning from a reference clip.

    python synthesize.py --ref_audio ref.wav --ref_text "transcript of ref" \
        --text "Moi, hou gaait mit joe?" --out out.wav

    # one sentence per line -> out_dir/0000.wav, 0001.wav, ...
    python synthesize.py --ref_audio ref.wav --ref_text "..." --text_file sentences.txt --out out_dir/

The reference should be 3-10 s of clean speech with an exact transcript.
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch

from model import BEST_GEN, load_model
from paths import ADAPTER, LANGUAGE_ID
from textnorm import normalize


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text")
    src.add_argument("--text_file", help="one sentence per line")
    ap.add_argument("--ref_audio", required=True)
    ap.add_argument("--ref_text", required=True)
    ap.add_argument("--out", required=True, help="wav path (--text) or output dir (--text_file)")
    ap.add_argument("--adapter", default=str(ADAPTER), help="LoRA adapter dir; 'none' = base model")
    ap.add_argument("--language", help="Defaults to frs for the adapter and de for the base")
    ap.add_argument("--num_step", type=int, default=BEST_GEN["num_step"])
    ap.add_argument("--guidance_scale", type=float, default=BEST_GEN["guidance_scale"])
    ap.add_argument("--speed", type=float, default=None, help="default: model's own duration estimate")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    texts = [args.text] if args.text else [l.strip() for l in open(args.text_file, encoding="utf-8") if l.strip()]
    if args.text:
        outs = [Path(args.out)]
    else:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        outs = [Path(args.out) / f"{i:04d}.wav" for i in range(len(texts))]

    adapter = None if args.adapter == "none" else args.adapter
    model = load_model(adapter)
    language = args.language or (LANGUAGE_ID if adapter else "de")
    ref_text = args.ref_text.strip()
    prompt = model.create_voice_clone_prompt(ref_audio=args.ref_audio, ref_text=ref_text)
    for i in range(0, len(texts), args.batch_size):
        chunk = texts[i:i + args.batch_size]
        torch.manual_seed(args.seed + i)
        wavs = model.generate(
            text=[normalize(t) for t in chunk],  # same normalization as the training data
            language=language,
            voice_clone_prompt=[prompt] * len(chunk),
            num_step=args.num_step, guidance_scale=args.guidance_scale, speed=args.speed,
        )
        for out, w in zip(outs[i:i + args.batch_size], wavs):
            sf.write(out, w, model.sampling_rate)
            print(out)


if __name__ == "__main__":
    main()
