"""Gate 3 - reliable answer via classical computer vision (OpenCV + NumPy, NO ML).

Pipeline per image:
 1. Axis calibration: least-squares line value = a*y_pixel + b through the known
    y-tick pixel positions (recorded by the renderer; spec VALUES are never used).
 2. For each bar, take its x-extent, scan the central strip for pixels of the series
    colour, find the contiguous run that touches the axis floor, take its top row.
 3. Convert the top row to a value with the calibration line.
 4. The extracted values must match the spec within `tolerance` AND the answer
    recomputed from the extracted values must equal the stored answer.
"""
from __future__ import annotations

import cv2
import numpy as np

from generator.questions import compute_answer
from generator.schema import RenderMeta, Sample, abs_path


def _hex_to_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.int16)


def calibrate(meta: RenderMeta) -> tuple[float, float]:
    """Return (a, b) so that value = a*y_px + b."""
    ys = np.array([t[1] for t in meta.y_ticks])
    vs = np.array([t[0] for t in meta.y_ticks])
    a, b = np.polyfit(ys, vs, 1)
    return float(a), float(b)


def extract_values(img_bgr: np.ndarray, meta: RenderMeta, series: list[str],
                   colors: list[str], strip_frac: float = 0.5,
                   color_tol: int = 14) -> dict[tuple[str, str], float | None]:
    """Pixel -> value for every bar. None when a bar cannot be found."""
    rgb = img_bgr[:, :, ::-1].astype(np.int16)
    a, b = calibrate(meta)
    px0, py0, px1, py1 = meta.plot_px
    top, bottom = int(np.floor(py0)), int(np.floor(py1))
    out: dict[tuple[str, str], float | None] = {}
    for bg in meta.bars:
        col = _hex_to_rgb(colors[series.index(bg.series)])
        w = bg.x1 - bg.x0
        c0 = int(np.ceil(bg.x0 + w * (1 - strip_frac) / 2))
        c1 = int(np.floor(bg.x1 - w * (1 - strip_frac) / 2))
        if c1 <= c0:
            c1 = c0 + 1
        mask = (np.abs(rgb[top:bottom + 1, c0:c1 + 1, :] - col) <= color_tol).all(axis=2)
        frac = mask.mean(axis=1)
        rows = np.where(frac >= 0.6)[0]
        if rows.size == 0:
            out[(bg.category, bg.series)] = None
            continue
        runs = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
        floor_row = bottom - top
        run = min(runs, key=lambda r: abs(int(r[-1]) - floor_row))   # run touching the axis floor
        if floor_row - int(run[-1]) > 6:                              # bar must reach the floor
            out[(bg.category, bg.series)] = None
            continue
        y_top = float(top + run[0])
        out[(bg.category, bg.series)] = a * y_top + b
    return out


def check_gate3(s: Sample, cfg: dict) -> tuple[bool, list[str]]:
    c = cfg["verify"]["gate3"]
    g = cfg["generation"]
    meta = s.spec.render
    if meta is None:
        return False, ["no_render_meta"]
    img = cv2.imread(str(abs_path(s.image)))
    if img is None:
        return False, ["image_unreadable"]
    ext = extract_values(img, meta, s.spec.series, g["series_colors"], c["strip_frac"], c["color_tol"])
    if any(v is None for v in ext.values()):
        return False, ["bar_not_found"]
    reasons = []
    step = c["round_to"]
    rec = {sr: [] for sr in s.spec.series}
    for sr in s.spec.series:
        for i, cat in enumerate(s.spec.categories):
            v = ext[(cat, sr)]
            if abs(v - s.spec.values[sr][i]) > c["tolerance"]:
                reasons.append("value_mismatch")
            rec[sr].append(round(v / step) * step)
    if compute_answer(s.spec.categories, rec, s.type, s.spec.qparams) != s.answer:
        reasons.append("answer_mismatch")
    return (len(reasons) == 0, sorted(set(reasons)))
