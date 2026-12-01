"""Normalize East Frisian spelling consistently for training and inference."""

import re
import unicodedata

_TABLE = str.maketrans({
    "‘": "'", "’": "'", "`": "'", "´": "'",
    "“": "'", "”": "'", "„": "'", '"': "'",
    "—": "-", "–": "-", "…": "...",
    " ": " ",
    "®": None, "*": None, "~": None, "[": None, "]": None,
})


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_TABLE).lower()
    text = re.sub(r"'{2,}", "'", text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()
