"""Figures -> results/figures/*.png.  python -m analysis.plots"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402

from analysis.stats import KNOBS, PRESETS, acc_table, control_table, load_joined, main_df  # noqa: E402
from analysis.taxonomy import CATS, add_failure_labels  # noqa: E402
from generator.schema import abs_path, load_config  # noqa: E402


def _out(cfg: dict) -> "Path":  # noqa: F821
    p = abs_path(f"{cfg['paths']['results_dir']}/figures")
    p.mkdir(parents=True, exist_ok=True)
    return p


def accuracy_vs_difficulty(df, out) -> None:
    t = acc_table(main_df(df), ["model", "preset"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, g in t.groupby("model"):
        g = g.set_index("preset").reindex([p for p in PRESETS if p in set(g["preset"])])
        x = [PRESETS.index(p) for p in g.index]
        ax.errorbar(x, g.acc, yerr=[(g.acc - g.lo).clip(lower=0), (g.hi - g.acc).clip(lower=0)], marker="o", capsize=3, label=m)
    ax.set_xticks(range(len(PRESETS)), PRESETS)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("accuracy (95% Wilson CI)")
    ax.set_xlabel("difficulty preset")
    ax.set_title("Accuracy vs difficulty")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_difficulty.png", dpi=150)
    plt.close(fig)


def model_heatmap(df, out) -> None:
    t = acc_table(main_df(df), ["model", "type"]).pivot(index="model", columns="type", values="acc")
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.7 * len(t)))
    im = ax.imshow(t.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(t.shape[1]), t.columns, rotation=30, ha="right")
    ax.set_yticks(range(t.shape[0]), t.index)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.values[i, j]:.0%}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="accuracy")
    ax.set_title("Model x question type accuracy")
    fig.tight_layout()
    fig.savefig(out / "model_heatmap.png", dpi=150)
    plt.close(fig)


def knob_effects(df, out, cfg=None) -> None:
    cfg = cfg or load_config()
    ct = control_table(df)
    if ct.empty:
        return
    knobs = [k for k in KNOBS if k in set(ct["knob"])]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, k in zip(axes.ravel(), knobs):
        sub = ct[ct.knob == k]
        for m, g in sub.groupby("model"):
            order = [str(x) for x in cfg["control"]["levels"][k]]   # config order, not alphabetical
            g = g.set_index("level").reindex([o for o in order if o in g["level"].values]).reset_index()
            ax.errorbar(g.level, g.acc, yerr=[(g.acc - g.lo).clip(lower=0), (g.hi - g.acc).clip(lower=0)], marker="o", capsize=3, label=m)
        ax.set_title(k)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.3)
    for ax in axes.ravel()[len(knobs):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Controlled experiments: one knob changed at a time (others at baseline)")
    fig.tight_layout()
    fig.savefig(out / "knob_effects.png", dpi=150)
    plt.close(fig)


def failure_taxonomy(dfl, out) -> None:
    f = dfl[dfl.failure.notna()]
    if f.empty:
        return
    t = f.groupby(["model", "failure"]).size().unstack(fill_value=0).reindex(columns=CATS, fill_value=0)
    t.plot(kind="bar", stacked=True, figsize=(8, 4.5), colormap="tab10")
    plt.ylabel("# wrong answers")
    plt.title("Failure taxonomy (automatic classifier)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out / "failure_taxonomy.png", dpi=150)
    plt.close()


def failure_gallery(dfl, out, per: int = 4) -> None:
    f = dfl[dfl.failure.notna() & (dfl.failure != "format_error")]
    cats = [c for c in CATS if c in set(f.failure)]
    if not cats:
        return
    fig, axes = plt.subplots(len(cats), per, figsize=(4 * per, 2.9 * len(cats)), squeeze=False)
    for i, c in enumerate(cats):
        ex = f[f.failure == c].sort_values("id").head(per)
        for j in range(per):
            ax = axes[i][j]
            ax.axis("off")
            if j < len(ex):
                r = ex.iloc[j]
                ax.imshow(mpimg.imread(str(abs_path(r["image"]))))
                ax.set_title(f"[{c}] {r['model']}\n{r['question'][:48]}\ngold={r['gold']}  model={r['parsed']}",
                             fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "failure_gallery.png", dpi=130)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    df = load_joined(cfg)
    out = _out(cfg)
    dfl = add_failure_labels(df, cfg["analysis"]["near_gap"], cfg["eval"]["numeric_abs_tol"])
    accuracy_vs_difficulty(df, out)
    model_heatmap(df, out)
    knob_effects(df, out, cfg)
    failure_taxonomy(dfl, out)
    failure_gallery(dfl, out, cfg["analysis"]["gallery_per_category"])
    print("figures ->", out)


if __name__ == "__main__":
    main()
