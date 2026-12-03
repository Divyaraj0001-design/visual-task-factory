"""Merge the 4 downloaded annotator CSVs into results/human_audit_filled.csv."""
import csv, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for f in sorted(glob.glob(str(ROOT / "results/audit/audit_part*_*.csv"))):
    rows += list(csv.DictReader(open(f, newline="", encoding="utf-8")))
cols = ["id", "image", "question", "answer_type", "human_answer", "annotator", "notes"]
with open(ROOT / "results/human_audit_filled.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print(len(rows), "rows;", sum(1 for r in rows if r["human_answer"].strip()), "answered")
