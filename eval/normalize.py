"""Answer parsing + normalisation (case, whitespace, units, numeric tolerance)."""
from __future__ import annotations

import re
from typing import Optional

_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_response(text: str) -> tuple[str, bool]:
    """Extract the raw answer from a model reply. Returns (raw, format_ok).

    The strict format is a line `ANSWER: <x>`. If it is missing we still try the last
    non-empty line but flag format_ok=False (counts as a format error in analysis).
    """
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)   # drop reasoning traces
    if not text.strip():
        return "", False
    m = re.findall(r"ANSWER\s*:\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("*`\"' "), True
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1].strip("*`\"' "), False


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def normalize_category(raw: str, categories: list[str]) -> Optional[str]:
    """Map free text to exactly one crop name, or None if absent/ambiguous."""
    if not raw:
        return None
    sq = _squash(raw)
    for c in categories:
        if sq == _squash(c):
            return c
    hits = [c for c in categories if re.search(rf"\b{re.escape(c.lower())}\b", raw.lower())]
    return hits[0] if len(hits) == 1 else None


def normalize_number(raw: str) -> Optional[float]:
    """Pull a number out of strings like 'Rs. 28/kg', '1,200', 'three', '28.0 rupees'."""
    if not raw:
        return None
    t = raw.lower().replace(",", "")
    for w, v in _WORDS.items():
        if re.fullmatch(rf"\W*{w}\W*", t):
            return float(v)
    nums = _NUM.findall(t)
    return float(nums[0]) if nums else None


def normalize(raw: str, answer_type: str, categories: list[str]):
    if answer_type == "category":
        return normalize_category(raw, categories)
    return normalize_number(raw)


def is_correct(raw: str, gold: str, answer_type: str, categories: list[str],
               abs_tol: float = 1.0) -> Optional[bool]:
    """True/False, or None if the reply could not be parsed into a valid answer."""
    pred = normalize(raw, answer_type, categories)
    if pred is None:
        return None
    if answer_type == "category":
        return pred == gold
    if answer_type == "integer":
        return abs(pred - float(gold)) < 1e-9
    return abs(pred - float(gold)) <= abs_tol
