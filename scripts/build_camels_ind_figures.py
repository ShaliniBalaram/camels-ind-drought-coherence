#!/usr/bin/env python3
"""Build first CAMELS-IND result figures."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/camels_ind_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/camels_ind_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
ONSET_CSV = ROOT / "data" / "processed" / "camels_ind_onset_lag_metrics.csv"
SENS_CSV = ROOT / "data" / "processed" / "camels_ind_active_network_threshold_sensitivity.csv"
ANTH_CSV = ROOT / "data" / "processed" / "camels_ind_anthropogenic_spearman.csv"
MONTHLY_SUMMARY = ROOT / "data" / "processed" / "camels_ind_observed_naturalised_summary.csv"
ANTH_ATTR = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient" / "attributes_csv" / "camels_ind_anth.csv"
OUT_PNG = FIG_DIR / "figure_camels_ind_pivot_results.png"
OUT_SVG = FIG_DIR / "figure_camels_ind_pivot_results.svg"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def anth_by_gid() -> dict[str, float]:
    out = {}
    for row in read_csv(ANTH_ATTR):
        gid = str(int(row["gauge_id"]))
        val = row["reservoir_index"]
        if val != "":
            out[gid] = float(val)
    return out


def main() -> int:
    onset = [r for r in read_csv(ONSET_CSV) if r["source"] == "observed"]
    sens = read_csv(SENS_CSV)
    monthly = read_csv(MONTHLY_SUMMARY)
    reservoir = anth_by_gid()

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)

    ax = axes[0, 0]
    for scale, color in [(30, "#246b8f"), (90, "#a43d3d")]:
        vals = [
            float(r["conditional_probability_1_30d"])
            for r in onset
            if int(r["scale_days"]) == scale and r["conditional_probability_1_30d"] != ""
        ]
        ax.hist(vals, bins=np.linspace(0, 0.8, 17), alpha=0.62, label=f"{scale}d SSI", color=color)
    ax.set_xlabel("Onset matching probability")
    ax.set_ylabel("Nested edges")
    ax.set_title("A. Daily onset timing is not saturated")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    thresholds = sorted({float(r["threshold"]) for r in sens})
    for scale, color in [(30, "#246b8f"), (90, "#a43d3d")]:
        vals = [float(r["active_edge_density"]) for r in sens if int(r["scale_days"]) == scale]
        ax.plot(thresholds, vals, marker="o", color=color, label=f"{scale}d SSI")
    ax.set_xlabel("Active-edge threshold")
    ax.set_ylabel("Active-edge density")
    ax.set_title("B. Threshold sensitivity")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    xs = []
    ys = []
    for r in onset:
        if int(r["scale_days"]) != 90 or r["conditional_probability_1_30d"] == "":
            continue
        ridx = reservoir.get(r["downstream_gauge_id"])
        if ridx is None:
            continue
        xs.append(ridx)
        ys.append(float(r["conditional_probability_1_30d"]))
    ax.scatter(xs, ys, s=22, color="#5c6b2f", alpha=0.78, edgecolor="none")
    ax.set_xscale("symlog", linthresh=0.001)
    ax.set_xlabel("Downstream reservoir index")
    ax.set_ylabel("90d onset matching probability")
    ax.set_title("C. Reservoir-index screen is weak support")

    ax = axes[1, 1]
    labels = [r["scale"] for r in monthly]
    raw = [float(r["median_observed_minus_naturalised_lag_probability"]) for r in monthly]
    adj = [float(r["median_zero_lag_adjusted_divergence"]) for r in monthly]
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, raw, width, color="#6b6f7a", label="Raw lag divergence")
    ax.bar(x + width / 2, adj, width, color="#b66a2c", label="Zero-lag adjusted")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Observed - naturalised")
    ax.set_title("D. Monthly contrast is secondary")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("CAMELS-IND daily drought coherence pivot", fontsize=14, fontweight="bold")
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_SVG)
    print(f"wrote {OUT_PNG} and {OUT_SVG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
