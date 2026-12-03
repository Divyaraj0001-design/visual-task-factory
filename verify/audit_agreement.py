"""Human-vs-reference agreement rate once results/human_audit.csv is filled in.

Usage: python -m verify.audit_agreement [path/to/filled.csv]
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict

from eval.normalize import is_correct
from generator.schema import abs_path, load_config, read_jsonl
from verify.gate1_blind import wilson


def agreement(csv_path: str, cfg: dict) -> dict:
    ds = {s.id: s for s in read_jsonl(abs_path(cfg["paths"]["dataset"]))}
    tol = cfg["eval"]["numeric_abs_tol"]
    n = k = skipped = 0
    per = defaultdict(lambda: [0, 0])
    wrong = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["human_answer"].strip():
                skipped += 1
                continue
            s = ds[r["id"]]
            ok = is_correct(r["human_answer"], s.answer, s.answer_type, s.spec.categories, tol)
            n += 1
            k += 1 if ok else 0
            per[s.type][0] += 1 if ok else 0
            per[s.type][1] += 1
            if not ok:
                wrong.append({"id": s.id, "human": r["human_answer"], "reference": s.answer})
    lo, hi = wilson(k, n)
    return {"n_labelled": n, "n_blank": skipped, "agreement": (k / n if n else None),
            "wilson95": [lo, hi], "per_type": {t: v[0] / v[1] for t, v in per.items()},
            "disagreements": wrong}


if __name__ == "__main__":
    cfg = load_config()
    p = sys.argv[1] if len(sys.argv) > 1 else str(abs_path(f"{cfg['paths']['results_dir']}/human_audit.csv"))
    rep = agreement(p, cfg)
    print(json.dumps({k: v for k, v in rep.items() if k != "disagreements"}, indent=2))
    out = abs_path(f"{cfg['paths']['results_dir']}/audit_report.json")
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("full report ->", out)
