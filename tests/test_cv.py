import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generator.build_dataset import build_sample  # noqa: E402
from generator.schema import load_config  # noqa: E402
from generator.spec import make_knobs  # noqa: E402
from verify.gate3_cv import calibrate, extract_values  # noqa: E402

CFG = load_config()
G3 = CFG["verify"]["gate3"]


def _max_err(s):
    img = cv2.imread(s.image)
    ext = extract_values(img, s.spec.render, s.spec.series, CFG["generation"]["series_colors"],
                         G3["strip_frac"], G3["color_tol"])
    errs = []
    for (cat, sr), v in ext.items():
        assert v is not None, f"bar not found {cat} {sr}"
        errs.append(abs(v - s.spec.values[sr][s.spec.categories.index(cat)]))
    return max(errs)


def test_cv_accuracy_across_knob_settings(tmp_path):
    """Extracted heights must match the spec within tolerance for all axis/grid/label settings."""
    combos = [dict(), dict(truncated_axis=True), dict(show_labels=True, grid="dense"),
              dict(rotation=90, grid="none"), dict(n_categories=10, truncated_axis=True, grid="sparse"),
              dict(tight_values=True, rotation=45, n_categories=8)]
    for i, kw in enumerate(combos):
        s = build_sample(CFG, make_knobs(CFG, **kw), "ctrl_t", 500 + i, "argmax", tmp_path, f"cv{i}")
        assert _max_err(s) <= G3["tolerance"], kw


def test_cv_bulk_pass_rate(tmp_path):
    ok = 0
    n = 25
    for i in range(n):
        kn = make_knobs(CFG, truncated_axis=bool(i % 2), n_categories=4 + i % 7, grid=["dense", "sparse", "none"][i % 3])
        s = build_sample(CFG, kn, "ctrl_t", 700 + i, "argmax", tmp_path, f"b{i}")
        ok += _max_err(s) <= G3["tolerance"]
    assert ok == n


def test_calibration_is_linear_and_monotone(tmp_path):
    s = build_sample(CFG, make_knobs(CFG), "ctrl_t", 9, "argmax", tmp_path, "cal")
    a, b = calibrate(s.spec.render)
    assert a < 0                                  # larger value = smaller pixel row
    for v, y in s.spec.render.y_ticks:
        assert abs(a * y + b - v) < 0.2


def test_cv_does_not_use_spec_values(tmp_path):
    """Tampering with spec values must not change what CV extracts."""
    s = build_sample(CFG, make_knobs(CFG), "ctrl_t", 31, "argmax", tmp_path, "tamper")
    img = cv2.imread(s.image)
    args = (img, s.spec.render, s.spec.series, CFG["generation"]["series_colors"])
    before = extract_values(*args)
    s.spec.values = {k: [0.0] * len(v) for k, v in s.spec.values.items()}
    after = extract_values(*args)
    assert before == after
