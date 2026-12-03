"""Generate raw tasks -> data/images/*.png + data/dataset.jsonl (all gates still unset).

Deterministic: sample i uses seed = base_seed + i; control experiments use their own
seed range. Run:  python -m generator.build_dataset [--n 1200]
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from generator.questions import QTYPES, make_question
from generator.render import render_chart
from generator.schema import Knobs, Sample, abs_path, load_config, write_jsonl
from generator.spec import PRESET_ORDER, make_knobs, make_spec, sample_knobs

log = logging.getLogger("generator")


def build_sample(cfg: dict, knobs: Knobs, preset: str, seed: int, qtype: str,
                 images_dir: Path, sample_id: str) -> Sample:
    """Build one fully-specified sample (render included). Pure function of its inputs."""
    spec = make_spec(cfg, knobs, seed)
    qrng = np.random.default_rng(seed + 10_000_019)
    q, ans, atype, qp = make_question(spec.categories, spec.values, qtype, qrng, knobs.tick_step)
    spec.qparams = qp
    img_path = images_dir / f"{sample_id}.png"
    spec.render = render_chart(spec, knobs, cfg, img_path, seed=seed)
    try:
        rel = img_path.relative_to(abs_path("."))   # repo-relative path in the dataset
    except ValueError:
        rel = img_path                               # outside the repo (e.g. demo temp dir)
    return Sample(id=sample_id, image=str(rel), spec=spec, question=q, answer=ans,
                  answer_type=atype, type=qtype, preset=preset, knobs=knobs, seed=seed)


def build_all(cfg: dict, n_raw: int | None = None) -> list[Sample]:
    g = cfg["generation"]
    n_raw = n_raw or g["n_raw"]
    images_dir = abs_path(cfg["paths"]["images_dir"])
    weights = np.array([g["preset_weights"][p] for p in PRESET_ORDER], dtype=float)
    weights /= weights.sum()
    samples: list[Sample] = []
    for i in range(n_raw):
        seed = g["base_seed"] + i
        rng = np.random.default_rng(seed)
        preset = PRESET_ORDER[int(rng.choice(len(PRESET_ORDER), p=weights))]
        knobs = sample_knobs(cfg, preset, rng)
        qtype = QTYPES[i % len(QTYPES)]            # balanced across question types
        samples.append(build_sample(cfg, knobs, preset, seed, qtype, images_dir, f"vtf-{seed}"))
        if (i + 1) % 100 == 0:
            log.info("generated %d/%d", i + 1, n_raw)

    # Controlled experiments: one knob changes, others stay at the baseline.
    n_ctrl = g.get("n_control_per_level", 0)
    ctrl_seed0 = g["base_seed"] + 1_000_000
    for knob, levels in cfg["control"]["levels"].items():
        for lvl in levels:
            for j in range(n_ctrl):
                seed = ctrl_seed0 + j            # SAME seeds across levels -> matched data
                qtype = QTYPES[j % len(QTYPES)]
                kn = make_knobs(cfg, **{knob: lvl})
                sid = f"ctrl-{knob}-{str(lvl).lower()}-{j}"
                samples.append(build_sample(cfg, kn, f"ctrl_{knob}", seed, qtype, images_dir, sid))
        log.info("control experiment done: %s", knob)
    return samples


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="override generation.n_raw")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    cfg = load_config(a.config)
    samples = build_all(cfg, a.n)
    n = write_jsonl(abs_path(cfg["paths"]["dataset"]), samples)
    log.info("wrote %d samples -> %s", n, cfg["paths"]["dataset"])


if __name__ == "__main__":
    main()
