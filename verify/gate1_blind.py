"""Gate 1 - visual necessity (blind test).

Ask a model each question WITHOUT the image (it only gets the list of crops, so chance
is well defined). If a question family (= question type) is answered above chance, the
question can be solved from priors/text alone, so the whole family is flagged and dropped.

Rule: flag if Wilson lower bound of blind accuracy > mean chance of the family.
This module talks to the eval code only through files:
  data/blind_sample.jsonl  ->  `python -m eval.run_eval --blind`  ->  results/blind_results.csv
"""
from __future__ import annotations

import csv
import math
import os
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from generator.schema import ROOT, Sample, abs_path, write_jsonl


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def chance_level(s: Sample, cfg: dict) -> float:
    """Probability of a correct answer by guessing, from the answer-space size."""
    n = len(s.spec.categories)
    if s.type in ("argmax", "argmin", "biggest_change"):
        return 1.0 / n
    if s.type == "pairwise":
        return 0.5
    if s.type in ("count_rose", "threshold_count"):
        return 1.0 / (n + 1)
    return float(cfg["verify"]["gate1"]["numeric_chance"])


def pick_family_sample(samples: list[Sample], k: int, seed: int = 0) -> list[Sample]:
    by: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by[s.type].append(s)
    rnd = random.Random(seed)
    out = []
    for t in sorted(by):
        items = sorted(by[t], key=lambda x: x.id)
        out += rnd.sample(items, min(k, len(items)))
    return out


def evaluate_blind(results_csv: str | Path, samples: list[Sample], cfg: dict,
                   min_valid: int = 10) -> dict[str, dict]:
    """Return {family: {n,k,acc,lo,hi,chance,flagged}} from the blind results CSV."""
    by_id = {s.id: s for s in samples}
    last: dict[str, dict] = {}
    with open(results_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("blind") == "1" and not r.get("error") and r["id"] in by_id:
                last[r["id"]] = r
    stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "k": 0, "chance": []})
    for i, r in last.items():
        s = by_id[i]
        st = stats[s.type]
        st["n"] += 1
        st["k"] += 1 if r["correct"] == "1" else 0
        st["chance"].append(chance_level(s, cfg))
    out = {}
    for t, st in stats.items():
        lo, hi = wilson(st["k"], st["n"])
        ch = sum(st["chance"]) / len(st["chance"])
        out[t] = {"n": st["n"], "k": st["k"], "acc": st["k"] / st["n"], "lo": lo, "hi": hi,
                  "chance": ch, "flagged": (lo > ch) if st["n"] >= min_valid else None}
    return out


def run_blind(survivors: list[Sample], cfg: dict) -> dict[str, dict] | None:
    """Sample per family, run the blind eval via the eval CLI, return family stats (or None)."""
    g1 = cfg["verify"]["gate1"]
    if g1.get("skip_if_no_keys") and not any(os.getenv(k) for k in
            ["GEMINI_KEY_1", "GROQ_API_KEY", "XAI_API_KEY", "EXTRA_API_KEY"]):
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except Exception:  # noqa: BLE001
            pass
        if not any(os.getenv(k) for k in ["GEMINI_KEY_1", "GROQ_API_KEY", "XAI_API_KEY", "EXTRA_API_KEY"]):
            return None
    sample = pick_family_sample(survivors, g1["sample_per_family"])
    sp = abs_path("data/blind_sample.jsonl")
    out_csv = abs_path(cfg["paths"]["results_dir"]) / "blind_results.csv"
    write_jsonl(sp, sample)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "eval.run_eval", "--blind", "--input", str(sp),
           "--out", str(out_csv), "--models", g1["model"], "--all"]
    subprocess.run(cmd, check=True, cwd=ROOT)
    return evaluate_blind(out_csv, sample, cfg)
