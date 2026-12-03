"""Export a random human-audit sheet (100-150 verified tasks). Reference answers are
NOT included so annotators stay blind. Fill `human_answer`, then run audit_agreement.py.
"""
from __future__ import annotations

import argparse
import csv
import random

from generator.schema import abs_path, load_config, read_jsonl


def export_audit(cfg: dict, out_csv: str | None = None) -> str:
    a = cfg["verify"]["audit"]
    samples = [s for s in read_jsonl(abs_path(cfg["paths"]["dataset"]))
               if s.verified and not s.preset.startswith("ctrl_")]
    rnd = random.Random(a["seed"])
    pick = rnd.sample(samples, min(a["n_samples"], len(samples)))
    out = abs_path(out_csv or f"{cfg['paths']['results_dir']}/human_audit.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "image", "question", "answer_type", "human_answer", "annotator", "notes"])
        for s in pick:
            w.writerow([s.id, s.image, s.question, s.answer_type, "", "", ""])
    return str(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    print("wrote", export_audit(load_config(), ap.parse_args().out))
