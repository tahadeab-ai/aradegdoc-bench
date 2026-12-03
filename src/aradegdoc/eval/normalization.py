"""Arabic text normalization and numeral script helpers for AraDegDoc-Bench."""

from __future__ import annotations

import re

ARABIC_INDIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
WESTERN_DIGITS = "0123456789"

_DIACRITICS_AND_TATWEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_WHITESPACE_RE = re.compile(r"\s+")
_DIGIT_RUN_RE = re.compile(rf"[{ARABIC_INDIC_DIGITS}{WESTERN_DIGITS}]+")

_ARABIC_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ة": "ه",
        "ى": "ي",
    }
)
_ARABIC_TO_WESTERN_DIGITS = str.maketrans(ARABIC_INDIC_DIGITS, WESTERN_DIGITS)


def normalize_arabic_text(text: str) -> str:
    """Normalize Arabic text without converting Arabic-Indic digits to Western digits."""
    cleaned = _DIACRITICS_AND_TATWEEL_RE.sub("", text)
    cleaned = cleaned.translate(_ARABIC_CHAR_MAP)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def extract_digit_runs(text: str) -> list[str]:
    """Return all contiguous sequences of Arabic-Indic or Western digits."""
    return _DIGIT_RUN_RE.findall(text)


def has_numeral_script_mismatch(gt: str | None, pred: str | None) -> bool:
    """Return True iff gt and pred share digit values after ٠-٩->0-9 but differ in digit script."""
    if gt is None or pred is None:
        return False
    gt_runs = extract_digit_runs(gt)
    pred_runs = extract_digit_runs(pred)
    if not gt_runs or not pred_runs:
        return False
    gt_western = [run.translate(_ARABIC_TO_WESTERN_DIGITS) for run in gt_runs]
    pred_western = [run.translate(_ARABIC_TO_WESTERN_DIGITS) for run in pred_runs]
    return gt_western == pred_western and gt_runs != pred_runs
