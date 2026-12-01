"""Write one OmniVoice JSONL per East Frisian split."""

import json

from paths import ALL_MANIFEST, LANGUAGE_ID, MANIFESTS


def main():
    rows = [json.loads(line) for line in ALL_MANIFEST.read_text(encoding="utf-8").splitlines()]
    for split in ("train", "dev", "test"):
        selected = [row for row in rows if row["split"] == split and 1 <= row["duration"] <= 20]
        # Many corpus WAVs have tight cuts. Keep the Gronings edge check for listening targets.
        if split == "test":
            selected = [row for row in selected if max(row["edge_start_db"], row["edge_end_db"]) <= -10]
        if not selected:
            raise ValueError(f"No usable clips in the {split} split")
        with (MANIFESTS / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for row in selected:
                item = {key: row[key] for key in ("id", "audio_path", "text", "speaker", "duration")}
                item["language_id"] = LANGUAGE_ID
                item["edge_db"] = max(row["edge_start_db"], row["edge_end_db"])
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"{split}: {len(selected)} clips, {sum(row['duration'] for row in selected) / 3600:.2f} h")


if __name__ == "__main__":
    main()
