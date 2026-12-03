"""One identical prompt for every model (strict answer format). Bump PROMPT_VERSION on any edit:
the version is part of the cache key."""
from __future__ import annotations

PROMPT_VERSION = "v1"

_HINT = {
    "category": "the crop name exactly as it appears on the chart's x-axis",
    "integer": "a single whole number",
    "number": "a single number in Rs/kg (no units, no words)",
}


def build_prompt(question: str, answer_type: str, blind: bool = False,
                 categories: list[str] | None = None) -> str:
    head = ("You are given a grouped bar chart of Indian mandi (crop market) prices in Rs/kg, "
            "with two bars per crop: 2025 and 2026. Read the chart carefully.")
    if blind:
        head = ("A grouped bar chart of Indian mandi crop prices in Rs/kg (two bars per crop: "
                "2025 and 2026) exists, but you can NOT see it. The chart shows "
                f"{len(categories or [])} crops: {', '.join(categories or [])}. "
                "Give your best guess.")
    return (f"{head}\n\nQuestion: {question}\n\n"
            f"Reply with ONLY one line in exactly this format:\nANSWER: <{_HINT[answer_type]}>\n"
            "Do not explain.")
