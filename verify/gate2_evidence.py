"""Gate 2 - evidence sufficiency.

A task passes only if the image contains enough evidence to answer it unambiguously:
 * the compared values differ by at least `min_gap` (no ties / near-ties),
 * thresholds are not within `threshold_margin` of any bar,
 * no bar the question depends on is hidden by the legend (pixel geometry check),
 * every needed bar sticks out of the axis floor by `min_bar_visible` units.
"""
from __future__ import annotations

from generator.schema import Sample


def _overlap(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0


def relevant_bars(s: Sample) -> set[tuple[str, str]]:
    """(category, series) pairs the question actually depends on."""
    qp, cats, series = s.spec.qparams, s.spec.categories, s.spec.series
    if s.type in ("pairwise", "difference"):
        return {(qp["a"], qp["year"]), (qp["b"], qp["year"])}
    if s.type in ("argmax", "argmin", "threshold_count"):
        return {(c, qp["year"]) for c in cats}
    return {(c, y) for c in cats for y in series}


def check_gate2(s: Sample, cfg: dict) -> tuple[bool, list[str]]:
    c = cfg["verify"]["gate2"]
    min_gap, margin, vis = c["min_gap"], c["threshold_margin"], c["min_bar_visible"]
    sp, qp, reasons = s.spec, s.spec.qparams, []
    cats, vals = sp.categories, sp.values
    sa, sb = sp.series[0], sp.series[1]
    idx = {cat: i for i, cat in enumerate(cats)}

    if s.type in ("argmax", "argmin"):
        v = sorted(vals[qp["year"]], reverse=(s.type == "argmax"))
        if abs(v[0] - v[1]) < min_gap:
            reasons.append("gap_top2_too_small")
    elif s.type == "pairwise":
        if abs(vals[qp["year"]][idx[qp["a"]]] - vals[qp["year"]][idx[qp["b"]]]) < min_gap:
            reasons.append("pair_gap_too_small")
    elif s.type == "difference":
        d = abs(vals[qp["year"]][idx[qp["a"]]] - vals[qp["year"]][idx[qp["b"]]])
        if d < 1:
            reasons.append("difference_is_zero")
    elif s.type == "count_rose":
        if any(abs(b - a) < min_gap for a, b in zip(vals[sa], vals[sb])):
            reasons.append("near_tie_between_years")
    elif s.type == "biggest_change":
        ch = sorted((abs(b - a) for a, b in zip(vals[sa], vals[sb])), reverse=True)
        if ch[0] - ch[1] < min_gap:
            reasons.append("top2_change_gap_too_small")
    elif s.type == "threshold_count":
        if any(abs(v - qp["threshold"]) < margin for v in vals[qp["year"]]):
            reasons.append("value_too_close_to_threshold")

    meta = sp.render
    if meta is None:
        reasons.append("no_render_meta")
    else:
        need = relevant_bars(s)
        for bg in meta.bars:
            if (bg.category, bg.series) not in need:
                continue
            v = vals[bg.series][idx[bg.category]]
            if v - meta.ymin < vis:
                reasons.append("bar_below_axis_floor")
            if meta.legend_px is not None:
                region = list(bg.rect_px)
                if bg.label_px:
                    region[1] = min(region[1], bg.label_px[1])
                if _overlap(region, meta.legend_px):
                    reasons.append("legend_hides_bar")
    return (len(reasons) == 0, sorted(set(reasons)))
