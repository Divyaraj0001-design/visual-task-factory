"""Markdown tables + plain-language insights with numbers.

  python -m analysis.report_tables            # writes results/tables/*.md and results/insights.md
  python -m analysis.report_tables --inject   # also fills the <!-- BEGIN:x -->..<!-- END:x --> blocks in docs/REPORT.md
"""
from __future__ import annotations

import argparse
import json
import re

import pandas as pd

from analysis.stats import (PRESETS, acc_table, control_table, knob_table, load_joined, main_df)
from analysis.taxonomy import CATS, add_failure_labels
from generator.schema import abs_path, load_config


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def fmt(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    t["acc (95% CI)"] = t.apply(lambda r: f"{r.acc:.1%} [{r.lo:.1%}, {r.hi:.1%}]", axis=1)
    return t.drop(columns=["acc", "lo", "hi"])


def build(cfg: dict) -> tuple[dict[str, str], str]:
    df = load_joined(cfg)
    m = main_df(df)
    dfl = add_failure_labels(df, cfg["analysis"]["near_gap"], cfg["eval"]["numeric_abs_tol"])
    tabs: dict[str, str] = {}
    tabs["acc_model"] = md(fmt(acc_table(m, ["model"])))
    tabs["acc_type"] = md(fmt(acc_table(m, ["model", "type"])))
    tp = acc_table(m, ["model", "preset"])
    tp["o"] = tp.preset.map({p: i for i, p in enumerate(PRESETS)})
    tabs["acc_preset"] = md(fmt(tp.sort_values(["model", "o"]).drop(columns="o")))
    tabs["acc_knob"] = md(fmt(knob_table(df)))
    ct = control_table(df)
    tabs["controlled"] = md(fmt(ct)) if not ct.empty else "_no control experiments in results_"
    fails = dfl[dfl.failure.notna()].groupby(["model", "failure"]).size().reset_index(name="count")
    tabs["failures"] = md(fails) if len(fails) else "_no failures_"

    I: list[str] = []
    for mod, g in acc_table(m, ["model"]).iterrows():
        I.append(f"- **{g.model}** answered {g.acc:.1%} of {int(g.n)} verified tasks correctly "
                 f"(95% CI {g.lo:.1%}-{g.hi:.1%}).")
    pr = tp.pivot(index="model", columns="preset", values="acc")
    for mod, r in pr.iterrows():
        if "easy" in r and "extreme" in r and pd.notna(r["easy"]) and pd.notna(r["extreme"]):
            I.append(f"- **{mod}** drops from {r['easy']:.1%} on *easy* to {r['extreme']:.1%} on *extreme* "
                     f"({(r['extreme'] - r['easy']) * 100:+.1f} percentage points).")
    ty = acc_table(m, ["type"]).sort_values("acc")
    I.append(f"- Hardest question type overall: **{ty.iloc[0].type}** ({ty.iloc[0].acc:.1%}); "
             f"easiest: **{ty.iloc[-1].type}** ({ty.iloc[-1].acc:.1%}).")
    if not ct.empty:
        eff = []
        for knob, g in ct.groupby("knob"):
            tot = g.groupby("level")[["k", "n"]].sum()
            lv = tot["k"] / tot["n"]
            eff.append((lv.max() - lv.min(), knob, lv.idxmin(), lv.idxmax(), lv.min(), lv.max(),
                        int(tot.loc[lv.idxmin(), "n"]), int(tot.loc[lv.idxmax(), "n"])))
        for d, knob, lo_l, hi_l, lo_a, hi_a, n_lo, n_hi in sorted(eff, reverse=True)[:3]:
            I.append(f"- Controlled experiment, **{knob}**: pooled accuracy is {hi_a:.1%} at "
                     f"`{hi_l}` (n={n_hi}) vs {lo_a:.1%} at `{lo_l}` (n={n_lo}) - a {d * 100:.1f} pp "
                     f"difference from changing only this knob (small n: see CIs in the table).")
    if len(fails):
        tot = fails.groupby("failure")["count"].sum().sort_values(ascending=False)
        top = tot.index[0]
        I.append(f"- Most common failure: **{top}** ({tot.iloc[0] / tot.sum():.0%} of {int(tot.sum())} "
                 f"classified errors).")
    fp = abs_path(f"{cfg['paths']['results_dir']}/funnel.json")
    if fp.exists():
        f = json.loads(fp.read_text())
        I.append(f"- Verification funnel: {f['raw']} raw -> {f['gate2']} pass Gate 2 -> {f['gate3']} pass "
                 f"Gate 3 -> **{f['verified']} verified** tasks.")
    return tabs, "\n".join(I)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inject", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    tabs, insights = build(cfg)
    out = abs_path(f"{cfg['paths']['results_dir']}/tables")
    out.mkdir(parents=True, exist_ok=True)
    for k, v in tabs.items():
        (out / f"{k}.md").write_text(v + "\n", encoding="utf-8")
    (abs_path(f"{cfg['paths']['results_dir']}/insights.md")).write_text(insights + "\n", encoding="utf-8")
    print(insights)
    if a.inject:
        rp = abs_path("docs/REPORT.md")
        txt = rp.read_text(encoding="utf-8")
        blocks = {**tabs, "insights": insights}
        for k, v in blocks.items():
            txt = re.sub(rf"(<!-- BEGIN:{k} -->).*?(<!-- END:{k} -->)",
                         lambda mm, v=v: f"{mm.group(1)}\n{v}\n{mm.group(2)}", txt, flags=re.S)
        rp.write_text(txt, encoding="utf-8")
        print("injected into docs/REPORT.md")


if __name__ == "__main__":
    main()
