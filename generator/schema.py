"""Frozen data contract (Pydantic) + tiny I/O helpers.

EVERY module reads/writes data/dataset.jsonl only through `Sample`.
Top-level fields are frozen:
{"id","image","spec","question","answer","answer_type","type","preset","knobs",
 "seed","verified","gate_results":{"gate1","gate2","gate3"}}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent

QTypes = Literal["argmax", "argmin", "pairwise", "difference", "count_rose",
                 "biggest_change", "threshold_count"]
AnswerType = Literal["category", "integer", "number"]


class Knobs(BaseModel):
    """Difficulty knobs. Each one is a visual challenge a model may fail on."""
    n_categories: int = Field(ge=2, le=14)
    show_labels: bool                      # numeric data labels printed on bars
    truncated_axis: bool                   # y-axis does not start at 0
    tight_values: bool                     # values packed in a narrow band (small gaps)
    legend_overlap: bool                   # legend drawn inside the plot area, tight headroom
    rotation: int                          # x tick label rotation: 0 / 45 / 90
    grid: Literal["none", "sparse", "dense"]
    tick_step: float                       # y tick spacing (derived from grid)


class BarGeom(BaseModel):
    """Pixel geometry (image coords, origin top-left) recorded by the renderer."""
    category: str
    series: str
    x0: float
    x1: float
    # rect_px is the *true* rectangle; used ONLY by Gate 2 (occlusion). The CV
    # extractor (Gate 3) never reads it: it uses x0/x1 + axis ticks + pixels.
    rect_px: list[float]
    label_px: Optional[list[float]] = None


class RenderMeta(BaseModel):
    width: int
    height: int
    plot_px: list[float]                   # [x0, y0, x1, y1] of the axes box
    y_ticks: list[tuple[float, float]]     # (value, y_pixel) calibration points
    ymin: float
    ymax: float
    bars: list[BarGeom]
    legend_px: Optional[list[float]] = None


class ChartSpec(BaseModel):
    """Everything needed to re-render the chart AND compute every answer."""
    title: str
    ylabel: str
    unit: str
    categories: list[str]
    series: list[str]
    values: dict[str, list[float]]         # series -> value per category
    qparams: dict[str, Any] = {}           # parameters of the question (year, crops, threshold)
    render: Optional[RenderMeta] = None


class GateResults(BaseModel):
    gate1: Optional[bool] = None           # None = not run
    gate2: Optional[bool] = None
    gate3: Optional[bool] = None


class Sample(BaseModel):
    id: str
    image: str                             # path relative to repo root
    spec: ChartSpec
    question: str
    answer: str                            # canonical string (crop name / int / number)
    answer_type: AnswerType
    type: QTypes
    preset: str                            # easy|medium|hard|extreme|ctrl_<knob>
    knobs: Knobs
    seed: int
    verified: bool = False
    gate_results: GateResults = GateResults()


# ----------------------------------------------------------------- I/O helpers
def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: str | Path) -> list[Sample]:
    out: list[Sample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Sample.model_validate_json(line))
    return out


def write_jsonl(path: str | Path, samples: Iterable[Sample]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.model_dump_json() + "\n")
            n += 1
    return n


def abs_path(rel: str | Path) -> Path:
    """Resolve a repo-relative path."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
