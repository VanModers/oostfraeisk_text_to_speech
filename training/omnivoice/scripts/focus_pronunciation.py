"""Reweight native pronunciation examples while keeping the baseline split."""

import argparse
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path


WORD = re.compile(r"[^\W\d_]+")
FOCUS = ("fuel", "rueb", "fläes", "säegen", "auerk", "genaau")
VOWELS = {
    "ue": re.compile(r"(?<![aôó])ue"),  # Exclude spellings like Auerk and blaauels.
    "üe": re.compile("üe"),
    "äe": re.compile("äe"),
    "ie": re.compile("ie"),
    "au": re.compile(r"(?<![aâe])au"),
    "aau": re.compile("aau"),
}
HELD_OUT = {"wuel", "häen"}
TARGET_EXPOSURES = 32
EXAMPLES_PER_VOWEL = 24


def build_training_rows(rows):
    words = [set(WORD.findall(row["text"].lower())) for row in rows]
    original = Counter(word for vocabulary in words for word in FOCUS if word in vocabulary)
    missing = [word for word in FOCUS if not original[word]]
    if missing:
        raise ValueError("Missing focus words in the training split: " + ", ".join(missing))
    if any(vocabulary & HELD_OUT for vocabulary in words):
        raise ValueError("The training split contains a held-out pronunciation word")

    repeats = Counter()
    for index, vocabulary in enumerate(words):
        for word in vocabulary.intersection(FOCUS):
            total = (TARGET_EXPOSURES + original[word] - 1) // original[word]
            repeats[index] = max(repeats[index], total - 1)

    # Give the same spelling more contexts without letting a frequent word
    # dominate its vowel group. Keep the focus words out of this pass.
    candidates = [i for i, vocabulary in enumerate(words) if not vocabulary.intersection(FOCUS)]
    random.Random(42).shuffle(candidates)
    for vowel, pattern in VOWELS.items():
        seen = set()
        selected = 0
        for index in candidates:
            matches = {word for word in words[index] if pattern.search(word)} - seen
            if not matches or repeats[index]:
                continue
            repeats[index] = 1
            seen.update(matches)
            selected += 1
            if selected == EXAMPLES_PER_VOWEL:
                break
        print(f"{vowel}: {selected} additional clips covering {len(seen)} word forms")

    weighted = list(rows)
    for index, count in sorted(repeats.items()):
        row = rows[index]
        weighted.extend(dict(row, id=f"focus{copy}_{row['id']}") for copy in range(1, count + 1))
    for word in FOCUS:
        effective = sum(1 + repeats[i] for i, vocabulary in enumerate(words) if word in vocabulary)
        print(f"{word}: {original[word]} native clips, {effective} entries per pass")
    return weighted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train = args.baseline / "train.jsonl"
    dev = args.baseline / "dev.jsonl"
    rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
    weighted = build_training_rows(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in weighted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copyfile(dev, args.output / dev.name)
    print(f"Training entries: {len(weighted)}, up from {len(rows)}")


if __name__ == "__main__":
    main()
