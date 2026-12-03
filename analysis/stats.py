"""Load results, join with dataset knobs, accuracy tables with Wilson 95% CIs."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from generator.schema import abs_path, load_config, read_jsonl

KNOBS = ["n_categories", "show_labels", "truncated_axis", "tight_values",
         "legend_overlap", "rotation", "grid"]
PRESETS = ["easy", "medium", "hard", "extreme"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_joined(cfg: dict | None = None, results_csv: str | Path | None = None) -> pd.DataFrame:
    """One row per (task, model). API-error rows are dropped; unparseable replies count as wrong."""
    cfg = cfg or load_config()
    rp = abs_path(results_csv or f"{cfg['paths']['results_dir']}/eval_results.csv")
    res = pd.read_csv(rp, dtype=str, keep_default_na=False)
    res = res[res["blind"] == "0"].drop_duplicates(["id", "model"], keep="last")
    res = res[res["error"] == ""].copy()
    res["correct"] = (res["correct"] == "1").astype(int)
    res["format_ok"] = res["format_ok"].astype(int)
    rows = []
    for s in read_jsonl(abs_path(cfg["paths"]["dataset"])):
        d = {"id": s.id, "image": s.image, "question": s.question, "spec": s.spec.model_dump(),
             "tick_step": s.knobs.tick_step, "n_cat": len(s.spec.categories)}
        d.update({k: getattr(s.knobs, k) for k in KNOBS})
        rows.append(d)
    df = res.merge(pd.DataFrame(rows), on="id", how="inner")
    return df


def acc_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, dropna=False)["correct"].agg(["sum", "count"]).reset_index()
    g.columns = by + ["k", "n"]
    ci = g.apply(lambda r: wilson(int(r.k), int(r.n)), axis=1)
    g["acc"] = g.k / g.n
    g["lo"] = [c[0] for c in ci]
    g["hi"] = [c[1] for c in ci]
    return g


def main_df(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["preset"].str.startswith("ctrl_")]


def control_table(df: pd.DataFrame) -> pd.DataFrame:
    """Controlled experiments: for each knob, accuracy per level (all other knobs at baseline)."""
    rows = []
    for knob in KNOBS:
        sub = df[df["preset"] == f"ctrl_{knob}"]
        if sub.empty:
            continue
        t = acc_table(sub, ["model", knob]).rename(columns={knob: "level"})
        t.insert(0, "knob", knob)
        t["level"] = t["level"].astype(str)
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def knob_table(df: pd.DataFrame) -> pd.DataFrame:
    """Observational per-knob accuracy on the main (preset) dataset."""
    rows = []
    for knob in KNOBS:
        t = acc_table(main_df(df), ["model", knob]).rename(columns={knob: "level"})
        t.insert(0, "knob", knob)
        t["level"] = t["level"].astype(str)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)
