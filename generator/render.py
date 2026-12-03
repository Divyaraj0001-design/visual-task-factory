"""Render a ChartSpec to a PNG with matplotlib and record pixel geometry.

Why geometry is recorded: Gate 2 needs to know if the legend hides a bar, and
Gate 3 needs the y-axis tick pixel positions to calibrate pixel->value.
Bars are drawn without anti-aliasing in exact series colours so a classical
CV pass (no ML) can find them reliably.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from generator.schema import BarGeom, ChartSpec, Knobs, RenderMeta

AX_RECT = [0.085, 0.25, 0.895, 0.60]  # left, bottom, width, height (figure fractions)
BAR_W = 0.38


def axis_limits(spec: ChartSpec, knobs: Knobs) -> tuple[float, float]:
    """Y-axis range. Truncated axis starts above 0; legend_overlap squeezes headroom."""
    allv = [v for s in spec.series for v in spec.values[s]]
    vmin, vmax, step = min(allv), max(allv), knobs.tick_step
    headroom = 2.0 if knobs.legend_overlap else (9.0 if knobs.show_labels else 6.0)
    ymin = 0.0
    if knobs.truncated_axis:
        ymin = max(5.0, math.floor((vmin - 6.0) / 5.0) * 5.0)
    ymax = ymin + math.ceil((vmax + headroom - ymin) / step) * step
    return ymin, ymax


def _to_img(box, H: int) -> list[float]:
    """Matplotlib display bbox (origin bottom-left) -> image coords (origin top-left)."""
    return [float(box.x0), float(H - box.y1), float(box.x1), float(H - box.y0)]


def render_chart(spec: ChartSpec, knobs: Knobs, cfg: dict, out_path: str | Path,
                 seed: int = 0) -> RenderMeta:
    g = cfg["generation"]
    colors = g["series_colors"]
    fig = Figure(figsize=tuple(g["figsize"]), dpi=g["dpi"], facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes(AX_RECT)
    n = len(spec.categories)
    x = np.arange(n, dtype=float)
    ymin, ymax = axis_limits(spec, knobs)

    bars = []  # (category, series, patch, value)
    for si, s in enumerate(spec.series):
        off = (si - 0.5) * BAR_W
        cont = ax.bar(x + off, spec.values[s], BAR_W, color=colors[si], linewidth=0,
                      antialiased=False, zorder=3, label=s)
        for ci, p in enumerate(cont.patches):
            bars.append((spec.categories[ci], s, p, spec.values[s][ci]))

    ax.set_ylim(ymin, ymax)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_yticks(np.arange(ymin, ymax + 1e-6, knobs.tick_step))
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xticks(x)
    ha = "right" if knobs.rotation == 45 else "center"
    ax.set_xticklabels(spec.categories, rotation=knobs.rotation, ha=ha,
                       rotation_mode="anchor" if knobs.rotation == 45 else "default",
                       fontsize=9 if n <= 8 else 8)
    ax.set_ylabel(spec.ylabel, fontsize=10)
    ax.set_axisbelow(True)
    if knobs.grid != "none":
        ax.yaxis.grid(True, color="#CFCFCF", linewidth=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.text(AX_RECT[0], 0.945, spec.title, fontsize=12, fontweight="bold", ha="left", va="center")

    handles = [Patch(facecolor=colors[i], label=s) for i, s in enumerate(spec.series)]
    if knobs.legend_overlap:
        loc = "upper left" if seed % 2 else "upper right"
        leg = ax.legend(handles=handles, loc=loc, ncol=2, fontsize=9, frameon=True,
                        facecolor="white", edgecolor="#888888", framealpha=1.0)
        leg.set_zorder(10)
    else:
        leg = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.01),
                        ncol=2, fontsize=9, frameon=False)

    labels = {}
    if knobs.show_labels:
        fs = 8 if n <= 7 else 6.5
        for cat, s, p, v in bars:
            t = ax.text(p.get_x() + p.get_width() / 2, v + 0.5, f"{int(round(v))}",
                        ha="center", va="bottom", fontsize=fs, zorder=4)
            labels[(cat, s)] = t

    fig.canvas.draw()
    H = int(fig.bbox.height)
    W = int(fig.bbox.width)
    plot = _to_img(ax.get_window_extent(), H)
    ticks = [(float(t), float(H - ax.transData.transform((0, t))[1])) for t in ax.get_yticks()]
    geoms = []
    for cat, s, p, v in bars:
        r = _to_img(p.get_window_extent(), H)
        r[3] = min(r[3], plot[3])  # bar is clipped at the axis floor
        lab = _to_img(labels[(cat, s)].get_window_extent(), H) if (cat, s) in labels else None
        geoms.append(BarGeom(category=cat, series=s, x0=r[0], x1=r[2], rect_px=r, label_px=lab))
    legend_px = _to_img(leg.get_window_extent(), H) if knobs.legend_overlap else None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=g["dpi"], facecolor="white", metadata={"Software": None})
    return RenderMeta(width=W, height=H, plot_px=plot, y_ticks=ticks, ymin=ymin, ymax=ymax,
                      bars=geoms, legend_px=legend_px)
