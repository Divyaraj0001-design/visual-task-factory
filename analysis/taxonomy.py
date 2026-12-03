"""Automatic failure classifier. Uses only the spec (ground truth) and the model's parsed answer.

Categories:
 format_error          reply could not be parsed into a valid answer
 series_confusion      answer is what you get by reading the OTHER year / opposite direction
 near_value_comparison wrong pick, but the true winner and the pick differ by <= near_gap
 counting_error        wrong integer count (not explained by series confusion)
 arithmetic_slip       difference question: reported a single bar, or the sum of the two bars
 scale_misread         axis/scale reading error: wrong numeric on a difference question, or an
                       unexplained wrong pick on a truncated-axis chart (heuristic)
 other                 wrong, none of the above
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from generator.questions import compute_answer

CATS = ["scale_misread", "series_confusion", "near_value_comparison",
        "counting_error", "arithmetic_slip", "format_error", "other"]


def classify(row, near_gap: float = 10.0, tol: float = 1.0) -> str | None:
    """Return a failure category, or None if the answer was correct."""
    if int(row["correct"]) == 1:
        return None
    pred = row["parsed"]
    if pred == "" or pred is None:
        return "format_error"
    sp, t, gold = row["spec"], row["type"], row["gold"]
    cats, vals, qp = sp["categories"], sp["values"], sp["qparams"]
    sa, sb = list(vals)[:2]
    idx = {c: i for i, c in enumerate(cats)}
    trunc = str(row["truncated_axis"]) == "True"

    if t in ("argmax", "argmin", "pairwise"):
        other = sb if qp["year"] == sa else sa
        if pred == compute_answer(cats, vals, t, {**qp, "year": other}):
            return "series_confusion"
        v = vals[qp["year"]]
        if pred in idx and abs(v[idx[gold]] - v[idx[pred]]) <= near_gap:
            return "near_value_comparison"
        return "scale_misread" if trunc else "other"
    if t == "biggest_change":
        ch = np.array(vals[sb]) - np.array(vals[sa])
        if pred in (cats[int(ch.argmax())], cats[int(ch.argmin())]):
            return "series_confusion"          # right size of move, wrong direction/series
        a = np.abs(ch)
        if pred in idx and abs(a[idx[gold]] - a[idx[pred]]) <= near_gap:
            return "near_value_comparison"
        return "scale_misread" if trunc else "other"
    if t in ("count_rose", "threshold_count"):
        p = float(pred)
        if t == "count_rose":
            alt = sum(1 for a, b in zip(vals[sa], vals[sb]) if b < a)
        else:
            other = sb if qp["year"] == sa else sa
            alt = sum(1 for v in vals[other] if v > qp["threshold"])
        if p == alt and str(alt) != gold:
            return "series_confusion"
        return "counting_error"
    if t == "difference":
        p = float(pred)
        a, b = vals[qp["year"]][idx[qp["a"]]], vals[qp["year"]][idx[qp["b"]]]
        if any(abs(p - x) <= tol for x in (a, b, a + b)):
            return "arithmetic_slip"
        other = sb if qp["year"] == sa else sa
        if abs(p - abs(vals[other][idx[qp["a"]]] - vals[other][idx[qp["b"]]])) <= tol:
            return "series_confusion"
        return "scale_misread"
    return "other"


def add_failure_labels(df: pd.DataFrame, near_gap: float = 10.0, tol: float = 1.0) -> pd.DataFrame:
    df = df.copy()
    df["failure"] = df.apply(lambda r: classify(r, near_gap, tol), axis=1)
    return df
