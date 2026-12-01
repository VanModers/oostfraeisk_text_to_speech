"""Expand written numbers and abbreviations in text submitted for synthesis."""

import re
import unicodedata
from datetime import date

from textnorm import normalize

# Number vocabulary and letter names from the Piper demo. The short forms
# are used before measurement units and in compounds such as tweiuntwintiğ.
_CARDINALS = (
    "nul", "äien", "twäj", "dräj", "fäär", "fîiv", "säes", "sööem", "âacht", "neegen",
    "tâajn", "elm", "twalm", "daartain", "fäärtain", "fiiftain", "sestain", "söömtain",
    "achttain", "neegentain",
)
_SHORT_CARDINALS = (
    "nul", "äin", "twei", "drei", "fäär", "fiif", "ses", "sööm", "acht", "neegen",
    "tain", "elf", "twalf",
)
_TENS = ("", "", "twintiğ", "daartiğ", "fäärtiğ", "fiiftiğ", "tsestiğ", "tsöömtiğ", "tachentiğ", "neegentiğ")
_ORDINALS = (
    "nulst", "êerst", "twäied", "dâard", "fäärd", "fîift", "säest", "sööemt", "âacht",
    "neegent", "tâajnt", "elft", "twalf", "daartâajnt", "fäärtâajnt", "fiiftâajnt",
    "sestâajnt", "söömtâajnt", "achttâajnt", "neegentâajnt",
)
_MONTHS = (
    "jannerwoi", "feeberwoi", "meert", "pril", "mâaj", "junii", "julii",
    "aaugust", "september", "oktoober", "nowember", "desember",
)
_LETTER_NAMES = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "aa", "bäi", "tsäi", "däi", "äi", "ef", "gäi", "haa", "ii", "jot", "kaa", "el", "em",
    "en", "oo", "päi", "kuu", "eer", "es", "täi", "uu", "fau", "wäi", "iks", "üpsilon", "tset",
), strict=True))
_ABBREVIATIONS = {
    "dr.": "dokter",
    "hr.": "heer",
    "fr.": "frâau",
    "nr.": "nümmer",
    "usw.": "un so wiider",
    "t.b.": "tau 'n biispil",
    "z.b.": "tau 'n biispil",
}
_UNITS = {
    "km": "kilomeeter", "cm": "tsentimeeter", "mm": "millimeeter", "kg": "kilogramm",
    "mg": "milligram", "m": "meeter", "g": "gram", "%": "prosent", "€": "oiro", "$": "duller",
}

_ABBREVIATION = re.compile(r"\b(?:(?:dr|hr|fr|nr|usw)\.|[tz]\.\s*b\.)(?!\w)", re.IGNORECASE)
_INITIALISM = re.compile(r"\b(?:(?:[A-Z]\.\s*)+[A-Z]\.?(?!\w)|[A-Z]{2,}\b)")
_DATE = re.compile(r"(?<![\w.])(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\w|\.\d)")
_ORDINAL = re.compile(r"(?<![\w.])(\d{1,9})\.(?=\s+([^\W\d_]\w*))")
_NUMBER = re.compile(
    r"(?<!\w)(?:(?P<currency>[€$])\s*)?(?P<sign>[+\-−])?"
    r"(?P<whole>[1-9]\d{0,2}(?:\.\d{3})+(?!\d|\.\d)|\d+)"
    r"(?:[,.](?P<fraction>\d+))?(?:\s*(?P<unit>(?i:km|cm|mm|kg|mg|m|g)|[%€$]))?(?!\w)"
)
_SYMBOLS = str.maketrans({"%": " prosent", "€": " oiro", "$": " duller", "§": "parógróóf "})


def _cardinal(value, *, short=False):
    if short and value < len(_SHORT_CARDINALS):
        return _SHORT_CARDINALS[value]
    if value < 20:
        return _CARDINALS[value]
    if value == 88:
        return "tachuntachentiğ"
    if value < 100:
        tens, ones = divmod(value, 10)
        return f"{_SHORT_CARDINALS[ones]}un{_TENS[tens]}" if ones else _TENS[tens]
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        prefix = f"{_SHORT_CARDINALS[hundreds]}hunnert" if hundreds > 1 else "hunnert"
        return prefix + (_cardinal(rest, short=short) if rest else "")
    if value < 1_000_000:
        thousands, rest = divmod(value, 1000)
        prefix = f"{_cardinal(thousands, short=True)} duusend" if thousands > 1 else "duusend"
    else:
        millions, rest = divmod(value, 1_000_000)
        prefix = "äin miljoon" if millions == 1 else f"{_cardinal(millions, short=True)} miljoonen"
    return f"{prefix} {_cardinal(rest, short=short)}" if rest else prefix


def _ordinal(value):
    return _ORDINALS[value] if value < len(_ORDINALS) else _cardinal(value) + "st"


def _expand_date(match):
    day, month, year = map(int, match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return match[0]
    return f"{_ordinal(day)} {_MONTHS[month - 1]} {_cardinal(year)}"


def _expand_ordinal(match):
    next_word = match[2]
    # A full stop followed by a capitalized sentence usually ends a cardinal.
    if next_word[0].islower() or next_word.lower() in _MONTHS:
        return _ordinal(int(match[1]))
    return match[0]


def _digits(text):
    return " ".join(_CARDINALS[int(digit)] for digit in text)


def _expand_number(match):
    digits = match["whole"].replace(".", "")
    fraction = match["fraction"]
    unit = match["unit"] or match["currency"]
    if len(digits) > 9 or (not fraction and len(digits) > 1 and int(digits[0]) == 0):
        spoken = _digits(digits)
    else:
        spoken = _cardinal(int(digits), short=bool(unit and not fraction))
    if fraction:
        spoken += f" kummó {_digits(fraction)}"
    if unit:
        spoken += f" {_UNITS[unit.lower()]}"
    if match["sign"]:
        spoken = ("plus " if match["sign"] == "+" else "minus ") + spoken
    return spoken


def _expand_abbreviation(match):
    key = "".join(match[0].lower().split())
    return _ABBREVIATIONS[key] + _trailing_period(match)


def _expand_initialism(match):
    spoken = " ".join(_LETTER_NAMES[letter] for letter in match[0] if letter in _LETTER_NAMES)
    return spoken + _trailing_period(match)


def _trailing_period(match):
    return "." if match[0].endswith(".") and not match.string[match.end():].strip() else ""


def normalize_for_speech(text: str) -> str:
    """Expand target text while case and punctuation are still available."""
    text = unicodedata.normalize("NFC", text)
    text = _DATE.sub(_expand_date, text)
    text = _ORDINAL.sub(_expand_ordinal, text)
    text = _NUMBER.sub(_expand_number, text)
    text = _ABBREVIATION.sub(_expand_abbreviation, text)
    text = _INITIALISM.sub(_expand_initialism, text)
    return normalize(text.translate(_SYMBOLS))
