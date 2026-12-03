"""Spec-first generation: seed -> knobs -> random data -> ChartSpec (no rendering here)."""
from __future__ import annotations

import numpy as np

from generator.schema import ChartSpec, Knobs

CROPS = ["Wheat", "Rice", "Maize", "Tomato", "Onion", "Potato", "Soybean",
         "Mustard", "Chana", "Groundnut", "Turmeric", "Garlic", "Bajra", "Jowar"]
MARKETS = ["Azadpur (Delhi)", "Vashi (Navi Mumbai)", "Koyambedu (Chennai)", "Indore",
           "Patna", "Ludhiana", "Jaipur", "Lasalgaon (Nashik)"]
PRESET_ORDER = ["easy", "medium", "hard", "extreme"]


def sample_knobs(cfg: dict, preset: str, rng: np.random.Generator) -> Knobs:
    """Draw knobs for a named preset (lists in config.yaml are sampled uniformly)."""
    p = cfg["presets"][preset]
    pick = lambda k: p[k][int(rng.integers(len(p[k])))]  # noqa: E731
    grid = pick("grid")
    return Knobs(
        n_categories=int(pick("n_categories")), show_labels=bool(pick("show_labels")),
        truncated_axis=bool(pick("truncated_axis")), tight_values=bool(pick("tight_values")),
        legend_overlap=bool(pick("legend_overlap")), rotation=int(pick("rotation")),
        grid=grid, tick_step=float(cfg["generation"]["tick_steps"][grid]))


def make_knobs(cfg: dict, **overrides) -> Knobs:
    """Build knobs from the control baseline + overrides (used by controlled experiments)."""
    d = dict(cfg["control"]["baseline"])
    d.update(overrides)
    d["tick_step"] = float(cfg["generation"]["tick_steps"][d["grid"]])
    return Knobs(**d)


def make_spec(cfg: dict, knobs: Knobs, seed: int) -> ChartSpec:
    """Random integer prices (Rs/kg) for two years. Fully determined by (knobs, seed).

    The rng always draws the same arrays (max size) before slicing, so toggling one
    knob in a controlled experiment keeps the underlying data as matched as possible.
    """
    g = cfg["generation"]
    rng = np.random.default_rng(seed)
    vmin, vmax = g["value_min"], g["value_max"]
    n = knobs.n_categories
    order = rng.permutation(len(CROPS))[:n]
    crops = [CROPS[i] for i in order]
    base_wide = rng.integers(vmin + 5, vmax - 10, size=14)
    center = int(rng.integers(35, 66))
    base_tight = center + rng.integers(-14, 15, size=14)
    sign = np.where(rng.random(14) < 0.5, -1, 1)               # year-on-year direction
    big = rng.integers(6, 13 if knobs.tight_values else 23, size=14)
    tiny = rng.integers(0, 5, size=14)                         # ~10% near-ties (Gate 2 must reject)
    mag = np.where(rng.random(14) < 0.10, tiny, big)
    mover, extra, has_mover = int(rng.integers(n)), int(rng.integers(6, 13)), rng.random() < 0.7
    base = (base_tight if knobs.tight_values else base_wide)[:n].astype(float)
    v25 = np.clip(np.round(base), vmin, vmax - 8)
    sign, mag = sign[:n].copy(), mag[:n].copy()
    if has_mover:   # one crop moves clearly more than the rest -> well-posed "biggest change"
        room_up, room_dn = vmax - 5 - v25[mover], v25[mover] - vmin
        sign[mover] = 1 if room_up >= room_dn else -1
        mag[mover] = min(int(mag.max()) + extra, int(max(room_up, room_dn)))
    v26 = np.clip(v25 + sign * mag, vmin, vmax - 5)
    market = MARKETS[int(rng.integers(len(MARKETS)))]
    s0, s1 = g["series"]
    return ChartSpec(
        title=f"Modal mandi price by crop - {market}",
        ylabel="Price (Rs/kg)", unit="Rs/kg", categories=crops, series=[s0, s1],
        values={s0: [float(x) for x in v25], s1: [float(x) for x in v26]})
