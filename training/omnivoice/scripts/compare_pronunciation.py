"""Render a matched listening test for East Frisian vowels."""

import argparse
import json
import re
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from paths import ADAPTER, MANIFESTS, ROOT, RUN
from spoken_text import normalize_for_speech


# The target vowels are documented in Oostfräisk Tóólleer, section 2.2.
# The buer and stäem examples are based on corpus sentences 0302 and 0263.
CASES = (
    ("rueb-seen", ("rueb",), "Ik heb 'n rueb säin."),
    ("rueb-sand", ("rueb",), "Up 't sand liğt 'n rueb."),
    ("wuel", ("wuel",), "Däi wuel is sâacht un warm."),
    ("fuel-phrase", ("fuel", "fläes"), "'n fuel fläes"),
    ("fuel-sentence", ("fuel", "fläes"), "Dor is noch 'n fuel fläes."),
    ("buer", ("buer",), 'Däi buer see teegen hum: "Duu sast gaud undloont worden."'),
    ("uem", ("weeruem",), "Ik kum weeruem, miin fründ."),
    ("staem", ("stäem", "buer"), "Däi buer laağde mit 'n dunker stäem."),
    ("häen", ("häen", "säegen"), "Däi häen sit in 't nüst t' aier bröyden, dat kan ik dii säegen."),
    ("short-diecht", ("diecht",), "Däi dööer is diecht."),
    ("auerk", ("auerk",), "Mörn for ik nóó Auerk."),
    ("genaau", ("genaau",), "Dat wäit ik genaau."),
    ("aauto-blaau", ("aauto", "blaau"), "Dat aauto is blaau."),
    ("control", ("rüeğ", "nuu"), "Mii daajt d' rüeğ seer un ik góó nuu up bäer."),
    # Full lines from texts/rec0.txt (56, 190, 322, 407, 882, 1023).
    (
        "long-diecht-gnueb", ("diecht", "gnueb"),
        "Doo ik däi melk tau d' köylskap uut hóól, dau ik nóóderhand däi köylskapsdööer diecht, "
        "indeem ik hum mit d' elbôoğ 'n gnueb geev. Woo daajst duu 't?",
    ),
    (
        "long-riisfael", ("riisfäel", "diecht", "poegen"),
        "Um däi riisfäel diecht bii miin huus kan ik in disser jorstiid fóók däi häiel nacht lang "
        "däi poegen kwakken höören.",
    ),
    (
        "long-saegen", ("säegen", "säegent"),
        "Jii bünt näit ferplicht't, wat t' säegen, doch dat, wat Jii säegent, kan teegen Jau ferwend't worden.",
    ),
    (
        "long-trielt", ("trielt",),
        "Doo däi tsuğ döör d' bóónhof fort, klingent fäel däi fensters un dat häiel huus trielt.",
    ),
    (
        "long-maeng", ("mäeng", "pepier", "äeng"),
        "Däi mäeng an pepier, däi in 'n land produsäärt word't, staajt in 'n äeng ferheltnis tau siin kultürniwo.",
    ),
    (
        "long-weekenaen", ("säeğt", "weekenäen"),
        "Tom het mii säeğt, dat häi un Marió beofsichtigent, tauken weekenäen an d' strand t' foren.",
    ),
)
VOICES = ROOT / "space/voices"
SEED = 0


def training_counts(cases):
    manifest = MANIFESTS / "train.jsonl"
    if not manifest.is_file():
        return None

    targets = {word for _, words, _ in cases for word in words}
    counts = Counter()
    speakers = defaultdict(set)
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            words = Counter(re.findall(r"[^\W\d_]+", row["text"].lower()))
            for target in words.keys() & targets:
                counts[target] += words[target]
                speakers[target].add(row["speaker"])
    return {word: (counts[word], len(speakers[word])) for word in sorted(targets)}


def render(adapter, label, voices, cases, output, args):
    import soundfile as sf
    import torch
    from omnivoice.models.omnivoice import VoiceClonePrompt

    from model import BEST_GEN, LANGUAGE_ID, load_model

    print(f"Loading {label} from {adapter}", flush=True)
    model = load_model(adapter, args.device, checkpoint=args.base_path)
    with torch.inference_mode():
        for voice in voices:
            prompt = VoiceClonePrompt.load(str(VOICES / f"{voice}.pt"))
            for name, _, text in cases:
                torch.manual_seed(SEED)
                audio = model.generate(
                    text=normalize_for_speech(text), language=LANGUAGE_ID,
                    voice_clone_prompt=prompt, num_step=args.num_step,
                    guidance_scale=BEST_GEN["guidance_scale"],
                )[0]
                path = output / f"{name}-{label}-{voice}.wav"
                sf.write(path, audio, model.sampling_rate, subtype="PCM_16")
                print(path.name, flush=True)
    del model
    torch.cuda.empty_cache()


def write_index(output, models, voices, cases, steps, counts):
    columns = [(label, voice) for voice in voices for label in models]
    lines = [
        '<!doctype html><meta charset="utf-8"><title>Oostfräisk pronunciation</title>',
        '<style>body{font:16px system-ui;margin:2rem}th,td{text-align:left;padding:.4rem}'
        'audio{width:15rem}td{vertical-align:top}</style>',
        '<h1>Oostfräisk pronunciation</h1>',
        f'<p>Listen for the glides in <b>ue</b> /ʊˑə/, <b>äe</b> /ɛˑə/, <b>ie</b> /ɪˑə/, '
        f'and <b>oe</b> /ɔˑə/.'
        f' Fixed voice prompts · {steps} steps · seed {SEED}.</p>',
    ]
    for label, adapter in models.items():
        lines.append(f'<p><b>{label.title()}</b> <code>{escape(str(adapter))}</code></p>')
    if counts is not None:
        summary = ", ".join(f"{word} ({hits} tokens, {speakers} speakers)"
                            for word, (hits, speakers) in counts.items())
        lines.append(f'<p>Exact word counts in the {escape(RUN.name)} training split · {escape(summary)}</p>')
    lines.append('<table><tr><th>Sentence and target words</th>' + ''.join(
        f'<th>{voice.title()} · {label.title()}</th>' for label, voice in columns
    ) + '</tr>')
    for name, targets, text in cases:
        targets = escape(", ".join(targets))
        lines.append(f'<tr><td>{escape(text)}<br><b>{targets}</b></td>' + ''.join(
            f'<td><audio controls preload="none" src="{name}-{label}-{voice}.wav"></audio></td>'
            for label, voice in columns
        ) + '</tr>')
    lines.append('</table>')
    (output / "index.html").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=ADAPTER, help="deployed adapter directory")
    parser.add_argument("--candidate", type=Path, default=RUN / "checkpoints/checkpoint-750")
    parser.add_argument("--output", type=Path, default=RUN / "pronunciation")
    parser.add_argument("--base-path", type=Path, help="local copy of the pinned OmniVoice base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-step", type=int, default=32, help="Space standard quality is 32 steps")
    parser.add_argument("--voice", choices=("female", "male"), action="append")
    parser.add_argument("--case", choices=[name for name, _, _ in CASES], action="append")
    parser.add_argument("--current-only", action="store_true", help="render just the baseline")
    args = parser.parse_args()

    models = {"current": args.current}
    if not args.current_only:
        models["candidate"] = args.candidate
    for adapter in models.values():
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            if not (adapter / filename).is_file():
                parser.error(f"Missing {adapter / filename}")
    if args.num_step < 1:
        parser.error("--num-step must be positive")

    voices = tuple(dict.fromkeys(args.voice or ("female", "male")))
    cases = [row for row in CASES if args.case is None or row[0] in args.case]
    if not all((VOICES / f"{voice}.pt").is_file() for voice in voices):
        parser.error(f"Missing one or more preset prompts in {VOICES}")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Use a new output directory. {args.output} already exists.")

    counts = training_counts(cases)
    for label, adapter in models.items():
        render(adapter, label, voices, cases, args.output, args)
    write_index(args.output, models, voices, cases, args.num_step, counts)
    print(f"Listening page: {args.output / 'index.html'}")


if __name__ == "__main__":
    main()
