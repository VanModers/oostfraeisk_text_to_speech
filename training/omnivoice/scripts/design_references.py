"""Design synthetic East Frisian voices with no reference recording."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import soundfile as sf
import torch

from model import BEST_GEN, load_model
from model_spec import BASE_REVISION, LANGUAGE_ID
from textnorm import normalize

REFERENCE_TEXT = "Moin! Up 't äen fan d' weğ is 'n tûun. Dor sit 'n iem up 'n blöyem."
VOICE_DESIGNS = {
    "female": "female, young adult, very high pitch",
    "male": "male, young adult, low pitch",
}


def design_references(model, output, *, voices, seed, steps, adapter_revision, language=LANGUAGE_ID):
    output.mkdir(parents=True, exist_ok=True)
    transcript = normalize(REFERENCE_TEXT)

    with torch.inference_mode():
        for voice, instruction in voices.items():
            torch.manual_seed(seed)
            start = perf_counter()
            waveform = model.generate(
                text=transcript,
                language=language,
                instruct=instruction,
                num_step=steps,
                guidance_scale=BEST_GEN["guidance_scale"],
            )[0]
            wav_path = output / f"{voice}.wav"
            sf.write(wav_path, waveform, model.sampling_rate, subtype="PCM_16")
            samples, sample_rate = sf.read(wav_path, dtype="float32")
            prompt = model.create_voice_clone_prompt((samples, sample_rate), ref_text=transcript)
            prompt.save(str(wav_path.with_suffix(".pt")))
            wav_path.with_suffix(".json").write_text(json.dumps({
                "text": REFERENCE_TEXT,
                "transcript": transcript,
                "language": language,
                "instruct": instruction,
                "base_revision": BASE_REVISION,
                "adapter_revision": adapter_revision,
                "seed": seed,
                "steps": steps,
                "guidance_scale": BEST_GEN["guidance_scale"],
                "device": str(model.device),
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{wav_path}: {len(waveform) / model.sampling_rate:.2f} s of audio, "
                  f"{perf_counter() - start:.1f} s to synthesize and encode", flush=True)


def main():
    from paths import ADAPTER

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=str(ADAPTER), help="LoRA adapter directory, or 'none' for base OmniVoice")
    parser.add_argument("--adapter-revision", help="record the source commit when known")
    parser.add_argument("--base-path", type=Path, help="use a local copy of the pinned base model")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", choices=tuple(VOICE_DESIGNS))
    parser.add_argument("--instruct", help="replace the design instructions for the selected --voice")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-step", type=int, default=BEST_GEN["num_step"])
    args = parser.parse_args()
    if args.instruct and not args.voice:
        parser.error("--instruct requires --voice")

    adapter = None if args.adapter == "none" else args.adapter
    voices = {args.voice: args.instruct or VOICE_DESIGNS[args.voice]} if args.voice else VOICE_DESIGNS
    model = load_model(adapter, args.device, checkpoint=args.base_path)
    design_references(
        model, args.output, voices=voices, seed=args.seed, steps=args.num_step,
        adapter_revision=args.adapter_revision if adapter else None,
        language=LANGUAGE_ID if adapter else None,
    )


if __name__ == "__main__":
    main()
