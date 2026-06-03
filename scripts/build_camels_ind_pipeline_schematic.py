#!/usr/bin/env python3
"""Build a reproducible workflow schematic for the CAMELS-IND ESIN draft."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/camels_ind_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/camels_ind_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
OUT_PNG = FIG_DIR / "figure_camels_ind_pipeline_workflow.png"
OUT_SVG = FIG_DIR / "figure_camels_ind_pipeline_workflow.svg"


STAGES = [
    {
        "label": "1. Streamflow ingestion",
        "detail": "CAMELS-IND v2.2\nobserved daily flow\n1980-2020",
        "output": "Schema QA\nsource hashes\ninventory",
        "color": "#d9eadf",
        "edge": "#4f7f63",
    },
    {
        "label": "2. Threshold estimation",
        "detail": "Gauge-specific\n31-day circular\nQ80 daily threshold",
        "output": "Daily thresholds\nQ70/Q90 sensitivity",
        "color": "#e8dfc7",
        "edge": "#9a7a31",
    },
    {
        "label": "3. Event extraction",
        "detail": "Pool short gaps\nretain >=15 drought days\nseverity diagnostics",
        "output": "6,123 events\n218 gauges",
        "color": "#dce6f2",
        "edge": "#456f9c",
    },
    {
        "label": "4. Nested-edge network",
        "detail": "Geometry-based\ndirect upstream-\ndownstream links",
        "output": "185 directed edges\nacyclic network QA",
        "color": "#eadde5",
        "edge": "#8c5672",
    },
    {
        "label": "5. Event matching",
        "detail": "Overlap first\nthen nearest onset\nwithin lag window",
        "output": "4,614 opportunities\n2,609 matches",
        "color": "#dde9e7",
        "edge": "#4d827c",
    },
    {
        "label": "6. Inference layer",
        "detail": "Year-level tests\ncrossed random effects\nENSO/storage controls",
        "output": "Climate-conditioned\ndrought-coherence\ninformation",
        "color": "#eadfd2",
        "edge": "#986d3e",
    },
]


def add_box(ax: plt.Axes, x: float, y: float, stage: dict[str, str]) -> None:
    box = FancyBboxPatch(
        (x, y),
        1.58,
        1.62,
        boxstyle="round,pad=0.04,rounding_size=0.025",
        linewidth=1.4,
        edgecolor=stage["edge"],
        facecolor=stage["color"],
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + 0.08, y + 1.38, stage["label"], ha="left", va="top", fontsize=9.4, fontweight="bold")
    ax.text(x + 0.08, y + 1.02, stage["detail"], ha="left", va="top", fontsize=8.2, linespacing=1.2)
    ax.text(
        x + 0.08,
        y + 0.38,
        stage["output"],
        ha="left",
        va="top",
        fontsize=7.8,
        linespacing=1.18,
        color="#333333",
    )


def add_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.4,
        color="#4a4a4a",
        shrinkA=2,
        shrinkB=2,
        zorder=3,
    )
    ax.add_patch(arrow)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13.4, 5.6), constrained_layout=True)
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    xs = [0.2, 1.95, 3.7, 5.45, 7.2, 8.95]
    y = 1.55
    for i, (x, stage) in enumerate(zip(xs, STAGES)):
        add_box(ax, x, y, stage)
        if i < len(STAGES) - 1:
            add_arrow(ax, (x + 1.6, y + 0.82), (xs[i + 1] - 0.03, y + 0.82))

    qa_box = FancyBboxPatch(
        (1.0, 0.26),
        8.8,
        0.72,
        boxstyle="round,pad=0.06,rounding_size=0.03",
        linewidth=1.0,
        edgecolor="#6d6d6d",
        facecolor="#f4f4f4",
        zorder=1,
    )
    ax.add_patch(qa_box)
    ax.text(
        5.4,
        0.62,
        "Provenance and QA run through the full pipeline: source notes, schema checks, nested-edge QA, event/match manifests, sensitivity outputs, and package manifest.",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#2d2d2d",
    )

    ax.text(
        0.2,
        3.76,
        "Reproducible event-network workflow for climate-conditioned drought coherence",
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
    )
    ax.text(
        0.2,
        3.48,
        "Daily observed streamflow is converted into a directed nested-catchment drought-event network, then summarized as a climate-conditioned information layer.",
        ha="left",
        va="bottom",
        fontsize=9.4,
        color="#4b4b4b",
    )

    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_SVG)
    print(f"wrote {OUT_PNG} and {OUT_SVG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
