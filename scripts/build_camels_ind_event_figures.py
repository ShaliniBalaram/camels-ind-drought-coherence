#!/usr/bin/env python3
"""Build CAMELS-IND event-based Q80 result figures."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/camels_ind_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/camels_ind_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
EVENTS_CSV = ROOT / "data" / "processed" / "camels_ind_threshold_events_q80.csv"
EDGE_CSV = ROOT / "data" / "processed" / "camels_ind_event_edge_metrics_q80.csv"
FLASH_CSV = ROOT / "data" / "processed" / "camels_ind_flash_slow_event_propagation_q80.csv"
CLIMATE_CSV = ROOT / "data" / "processed" / "camels_ind_climate_conditioned_event_propagation_q80.csv"
CLIMATE_YEAR_CSV = ROOT / "data" / "processed" / "camels_ind_climate_year_level_matched_fraction_q80.csv"
HUMAN_CSV = ROOT / "data" / "processed" / "camels_ind_event_human_influence_spearman_q80.csv"
OUT_PNG = FIG_DIR / "figure_camels_ind_event_results_q80.png"
OUT_SVG = FIG_DIR / "figure_camels_ind_event_results_q80.svg"


LABELS = {
    "matched_fraction": "Matched fraction",
    "buffering_fraction_unmatched": "Buffering fraction",
    "median_onset_lag_days": "Median lag",
    "median_severity_ratio": "Severity ratio",
    "median_severity_ratio_flow_normalized": "Flow-normalized severity ratio",
    "median_mean_deficit_ratio_flow_normalized": "Flow-normalized mean-deficit ratio",
    "median_duration_ratio": "Duration ratio",
    "reservoir_index": "Reservoir index",
    "num_dams": "Dam count",
    "n_dams": "Dam count",
    "log1p_res_store_sum": "Storage",
    "log1p_total_storage": "Total storage",
    "pop_density_2020": "Population density",
    "pop_density_change_2000_2020": "Population change",
    "urban_frac_change_1985_2005": "Urban change",
    "crops_frac_change_1985_2005": "Crop change",
}


def clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def short_label(metric: str, predictor: str) -> str:
    return f"{LABELS.get(metric, metric)} vs {LABELS.get(predictor, predictor)}"


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENTS_CSV)
    edges = pd.read_csv(EDGE_CSV)
    flash = pd.read_csv(FLASH_CSV)
    climate = pd.read_csv(CLIMATE_CSV)
    climate_year = pd.read_csv(CLIMATE_YEAR_CSV) if CLIMATE_YEAR_CSV.exists() else pd.DataFrame()
    human = pd.read_csv(HUMAN_CSV)

    fig, axes = plt.subplots(3, 2, figsize=(12.2, 11.0), constrained_layout=True)

    ax = axes[0, 0]
    durations = clean_numeric(events["duration_days"])
    bins = np.array([15, 20, 30, 45, 60, 90, 120, 180, 260])
    ax.hist(durations, bins=bins, color="#287c7c", alpha=0.82)
    ax.axvline(float(durations.median()), color="#1d1d1d", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_xticks([15, 30, 60, 120, 240])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Event duration (days)")
    ax.set_ylabel("Drought events")
    ax.set_title("A. Q80 threshold events")

    ax = axes[0, 1]
    matched_fraction = clean_numeric(edges["matched_fraction"])
    ax.hist(matched_fraction, bins=np.linspace(0, 1, 16), color="#446b9e", alpha=0.84)
    ax.axvline(float(matched_fraction.median()), color="#1d1d1d", linewidth=1.2)
    ax.set_xlabel("Matched upstream-event fraction")
    ax.set_ylabel("Direct nested edges")
    ax.set_title("B. Event matching is partially buffered")
    ax.set_xlim(0, 1)

    ax = axes[1, 0]
    lags = clean_numeric(edges["median_onset_lag_days"])
    ax.hist(lags, bins=np.arange(-40, 65, 5), color="#b65b38", alpha=0.84)
    ax.axvline(0, color="#1d1d1d", linewidth=1.0)
    ax.axvline(float(lags.median()), color="#7a1f1f", linewidth=1.2)
    ax.set_xlabel("Median downstream onset lag (days)")
    ax.set_ylabel("Direct nested edges")
    ax.set_title("C. Matched events are usually near-synchronous")

    ax = axes[1, 1]
    flash = flash.set_index("event_class").loc[["flash", "slow"]].reset_index()
    x = np.arange(len(flash))
    ax.bar(x, flash["matched_fraction"], color=["#d99a2b", "#6c7041"], width=0.58)
    ax.set_xticks(x, ["Strict flash", "Other"])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Matched fraction")
    ax.set_title("D. Strict-flash and non-flash matching")
    ax2 = ax.twinx()
    ax2.plot(x, flash["median_mean_deficit_ratio_flow_normalized"], color="#2b2b2b", marker="o", linewidth=1.6)
    ax2.set_ylabel("Median flow-normalized mean-deficit ratio")
    ax2.set_ylim(0, max(2.0, float(flash["median_mean_deficit_ratio_flow_normalized"].max()) * 1.25))
    for xi, row in flash.iterrows():
        ax.text(
            xi,
            max(0.04, row["matched_fraction"] - 0.055),
            f"{row['matched_fraction']:.2f}",
            ha="center",
            va="top",
            fontsize=8,
            color="white",
            fontweight="bold",
        )

    ax = axes[2, 0]
    if not climate_year.empty:
        year_panel = climate_year[climate_year["subset"] == "all_events"].copy()
        groups = [("non_suppressing", "Other", "#5e738a"), ("monsoon_suppressing", "ENSO", "#b34a4a")]
        for xpos, (group, label, color) in enumerate(groups):
            vals = clean_numeric(year_panel.loc[year_panel["suppressing_class"] == group, "matched_fraction"])
            offsets = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(np.full(len(vals), xpos) + offsets, vals, s=28, color=color, alpha=0.76, edgecolor="none")
            ax.plot([xpos - 0.22, xpos + 0.22], [float(vals.mean()), float(vals.mean())], color="#1d1d1d", linewidth=1.4)
        ax.set_xticks([0, 1], ["Other years", "ENSO years"])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Year-level matched fraction")
        ax.set_title("E. ENSO signal at monsoon-year level")
    else:
        climate_bin = climate[
            (climate["grouping"] == "suppressing_binary")
            & (climate["climate_group"].isin(["monsoon_suppressing", "non_suppressing"]))
        ].copy()
        order = ["all_events", "monsoon_start_events"]
        labels = ["All", "JJAS start"]
        width = 0.36
        x = np.arange(len(order))
        colors = {"monsoon_suppressing": "#b34a4a", "non_suppressing": "#5e738a"}
        climate_labels = {"monsoon_suppressing": "ENSO suppressing", "non_suppressing": "other monsoon years"}
        for offset, group in [(-width / 2, "monsoon_suppressing"), (width / 2, "non_suppressing")]:
            vals = []
            for subset in order:
                row = climate_bin[(climate_bin["subset"] == subset) & (climate_bin["climate_group"] == group)]
                vals.append(float(row["matched_fraction"].iloc[0]))
            ax.bar(x + offset, vals, width, color=colors[group], label=climate_labels[group])
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 0.85)
        ax.set_ylabel("Matched fraction")
        ax.set_title("E. ENSO-only hydrological-year screen")
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[2, 1]
    human = human.copy()
    human["spearman_rho"] = pd.to_numeric(human["spearman_rho"], errors="coerce")
    top = human.dropna(subset=["spearman_rho"]).assign(abs_rho=lambda d: d["spearman_rho"].abs())
    top = top.sort_values("abs_rho", ascending=False).head(8).sort_values("spearman_rho")
    y = np.arange(len(top))
    colors = np.where(top["spearman_rho"] >= 0, "#4f7f52", "#9e5a62")
    ax.barh(y, top["spearman_rho"], color=colors, alpha=0.86)
    ax.axvline(0, color="#1d1d1d", linewidth=0.8)
    ax.axvline(-0.25, color="#8f8f8f", linewidth=0.8, linestyle=":")
    ax.axvline(0.25, color="#8f8f8f", linewidth=0.8, linestyle=":")
    ax.set_yticks(y, [short_label(r.metric, r.predictor) for r in top.itertuples()], fontsize=7)
    ax.set_xlim(-0.3, 0.3)
    ax.set_xlabel("Spearman rho")
    ax.set_title("F. Human-attribute screens are weak")

    fig.suptitle("CAMELS-IND Q80 event-based drought coherence", fontsize=15, fontweight="bold")
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_SVG)
    print(f"wrote {OUT_PNG} and {OUT_SVG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
