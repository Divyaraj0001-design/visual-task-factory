"""Question generation AND the single source of truth for answer computation.

Answers are computed from the spec by construction. No LLM, no evaluated model is
ever consulted. `compute_answer` is also reused by Gate 3 on CV-extracted values.
"""
from __future__ import annotations

from typing import Any

import numpy as np

QTYPES = ["argmax", "argmin", "pairwise", "difference", "count_rose",
          "biggest_change", "threshold_count"]
ANSWER_TYPES = {"argmax": "category", "argmin": "category", "pairwise": "category",
                "biggest_change": "category", "difference": "number",
                "count_rose": "integer", "threshold_count": "integer"}


def compute_answer(categories: list[str], values: dict[str, list[float]], qtype: str,
                   qp: dict[str, Any]) -> str:
    """Canonical answer string for (chart values, question type, question params)."""
    s_a, s_b = list(values.keys())[:2]
    cats = list(categories)

    def val(series: str, cat: str) -> float:
        return values[series][cats.index(cat)]

    if qtype in ("argmax", "argmin"):
        arr = np.array(values[qp["year"]], dtype=float)
        return cats[int(arr.argmax() if qtype == "argmax" else arr.argmin())]
    if qtype == "pairwise":
        a, b = qp["a"], qp["b"]
        return a if val(qp["year"], a) > val(qp["year"], b) else b
    if qtype == "difference":
        d = abs(val(qp["year"], qp["a"]) - val(qp["year"], qp["b"]))
        return str(int(d)) if float(d).is_integer() else f"{d:.1f}"
    if qtype == "count_rose":
        return str(int(sum(1 for a, b in zip(values[s_a], values[s_b]) if b > a)))
    if qtype == "biggest_change":
        ch = np.abs(np.array(values[s_b], dtype=float) - np.array(values[s_a], dtype=float))
        return cats[int(ch.argmax())]
    if qtype == "threshold_count":
        return str(int(sum(1 for v in values[qp["year"]] if v > qp["threshold"])))
    raise ValueError(f"unknown question type {qtype}")


def make_question(categories: list[str], values: dict[str, list[float]], qtype: str,
                  rng: np.random.Generator, tick_step: float) -> tuple[str, str, str, dict]:
    """Return (question, answer, answer_type, qparams)."""
    series = list(values.keys())
    year = series[int(rng.integers(2))]
    qp: dict[str, Any] = {}
    if qtype == "argmax":
        qp = {"year": year}
        q = f"In {year}, which crop has the highest price?"
    elif qtype == "argmin":
        qp = {"year": year}
        q = f"In {year}, which crop has the lowest price?"
    elif qtype == "pairwise":
        i, j = rng.choice(len(categories), size=2, replace=False)
        qp = {"year": year, "a": categories[int(i)], "b": categories[int(j)]}
        q = f"In {year}, which has the higher price: {qp['a']} or {qp['b']}?"
    elif qtype == "difference":
        i, j = rng.choice(len(categories), size=2, replace=False)
        qp = {"year": year, "a": categories[int(i)], "b": categories[int(j)]}
        q = (f"In {year}, what is the difference in price (in Rs/kg) between "
             f"{qp['a']} and {qp['b']}?")
    elif qtype == "count_rose":
        q = f"For how many crops is the {series[1]} price higher than the {series[0]} price?"
    elif qtype == "biggest_change":
        q = (f"Which crop shows the largest absolute change in price between "
             f"{series[0]} and {series[1]}?")
    elif qtype == "threshold_count":
        allv = np.array(values[year], dtype=float)
        lo = int(np.floor(allv.min() / tick_step)) + 1
        hi = int(np.ceil(allv.max() / tick_step)) - 1
        k = int(rng.integers(lo, max(lo, hi) + 1))
        qp = {"year": year, "threshold": float(k * tick_step)}
        q = f"In {year}, how many crops have a price above {int(qp['threshold'])} Rs/kg?"
    else:
        raise ValueError(qtype)
    return q, compute_answer(categories, values, qtype, qp), ANSWER_TYPES[qtype], qp
