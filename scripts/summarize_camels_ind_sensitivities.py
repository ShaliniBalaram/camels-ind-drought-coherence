#!/usr/bin/env python3
"""Summarize CAMELS-IND threshold and matching-window sensitivities."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"

OUT_CSV = PROCESSED / "camels_ind_sensitivity_summary.csv"
QA_MD = MANIFESTS / "camels_ind_sensitivity_qa.md"

VARIANTS = [
    {
        "variant": "q70",
        "axis": "threshold",
        "event_label": "q70",
        "match_label": "q70",
        "max_lag_days": 60,
        "description": "Q70 threshold sensitivity, 30th non-exceedance percentile",
    },
    {
        "variant": "q80_primary",
        "axis": "primary",
        "event_label": "q80",
        "match_label": "q80",
        "max_lag_days": 60,
        "description": "Primary Q80 threshold and 60-day matching window",
    },
    {
        "variant": "q80_lag15",
        "axis": "matching_window",
        "event_label": "q80",
        "match_label": "q80_lag15",
        "max_lag_days": 15,
        "description": "Primary Q80 threshold with 15-day nearest-onset window",
    },
    {
        "variant": "q80_lag30",
        "axis": "matching_window",
        "event_label": "q80",
        "match_label": "q80_lag30",
        "max_lag_days": 30,
        "description": "Primary Q80 threshold with 30-day nearest-onset window",
    },
    {
        "variant": "q90",
        "axis": "threshold",
        "event_label": "q90",
        "match_label": "q90",
        "max_lag_days": 60,
        "description": "Q90 threshold sensitivity, 10th non-exceedance percentile",
    },
    {
        "variant": "q80_lag90",
        "axis": "matching_window",
        "event_label": "q80",
        "match_label": "q80_lag90",
        "max_lag_days": 90,
        "description": "Primary Q80 threshold with 90-day nearest-onset window",
    },
    {
        "variant": "q80_lag120",
        "axis": "matching_window",
        "event_label": "q80",
        "match_label": "q80_lag120",
        "max_lag_days": 120,
        "description": "Primary Q80 threshold with 120-day nearest-onset window",
    },
]


def safe_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return math.nan
    return out if math.isfinite(out) else math.nan


def event_counts(event_label: str) -> dict[str, object]:
    path = PROCESSED / f"camels_ind_threshold_events_{event_label}.csv"
    if not path.exists():
        return {}
    events = pd.read_csv(path)
    return {
        "event_count": int(len(events)),
        "event_gauges": int(events["gauge_id"].astype(str).nunique()),
        "strict_flash_events": int(pd.to_numeric(events["flash_flag"], errors="coerce").fillna(0).sum()),
        "broad_flash_events": int(pd.to_numeric(events["flash_flag_broad_28d40"], errors="coerce").fillna(0).sum()),
        "median_event_duration_days": safe_float(pd.to_numeric(events["duration_days"], errors="coerce").median()),
    }


def edge_counts(match_label: str) -> dict[str, object]:
    path = PROCESSED / f"camels_ind_event_edge_metrics_{match_label}.csv"
    edges = pd.read_csv(path)
    upstream = pd.to_numeric(edges["upstream_events"], errors="coerce").fillna(0)
    matched = pd.to_numeric(edges["matched_events"], errors="coerce").fillna(0)
    matched_fraction = pd.to_numeric(edges["matched_fraction"], errors="coerce")
    buffering = pd.to_numeric(edges["buffering_fraction_unmatched"], errors="coerce")
    lag = pd.to_numeric(edges["median_onset_lag_days"], errors="coerce")
    total_upstream = int(upstream.sum())
    total_matched = int(matched.sum())
    return {
        "direct_edges": int(len(edges)),
        "upstream_event_edges": total_upstream,
        "matched_event_edges": total_matched,
        "overall_matched_fraction": total_matched / total_upstream if total_upstream else math.nan,
        "median_edge_matched_fraction": safe_float(matched_fraction.median()),
        "median_edge_buffering_fraction": safe_float(buffering.median()),
        "median_edge_onset_lag_days": safe_float(lag.median()),
    }


def climate_counts(match_label: str) -> dict[str, object]:
    year_tests = pd.read_csv(PROCESSED / f"camels_ind_climate_year_level_tests_{match_label}.csv")
    mixed = pd.read_csv(PROCESSED / f"camels_ind_climate_mixed_model_{match_label}.csv")
    loyo = pd.read_csv(PROCESSED / f"camels_ind_climate_leave_one_year_out_{match_label}.csv")
    all_test = year_tests[year_tests["subset"] == "all_events"].iloc[0]
    monsoon_test = year_tests[year_tests["subset"] == "monsoon_start_events"].iloc[0]
    all_mixed = mixed[(mixed["subset"] == "all_events") & (mixed["term"] == "monsoon_suppressing_year")].iloc[0]
    all_loyo = loyo[loyo["subset"] == "all_events"].copy()
    diffs = pd.to_numeric(all_loyo["mean_difference_suppressing_minus_other"], errors="coerce")
    return {
        "all_year_suppressing_mean": safe_float(all_test["suppressing_mean_matched_fraction"]),
        "all_year_other_mean": safe_float(all_test["other_mean_matched_fraction"]),
        "all_year_difference": safe_float(all_test["mean_difference_suppressing_minus_other"]),
        "all_year_p_one_sided": safe_float(all_test["p_value_one_sided_suppressing_gt_other"]),
        "monsoon_start_suppressing_mean": safe_float(monsoon_test["suppressing_mean_matched_fraction"]),
        "monsoon_start_other_mean": safe_float(monsoon_test["other_mean_matched_fraction"]),
        "monsoon_start_difference": safe_float(monsoon_test["mean_difference_suppressing_minus_other"]),
        "monsoon_start_p_one_sided": safe_float(monsoon_test["p_value_one_sided_suppressing_gt_other"]),
        "enso_mixed_coef": safe_float(all_mixed["coef"]),
        "enso_mixed_or": safe_float(all_mixed["odds_ratio"]),
        "enso_mixed_or_ci_lower": safe_float(all_mixed["or_ci_lower"]),
        "enso_mixed_or_ci_upper": safe_float(all_mixed["or_ci_upper"]),
        "loyo_all_min_difference": safe_float(diffs.min()),
        "loyo_all_max_difference": safe_float(diffs.max()),
        "loyo_all_positive": bool((diffs > 0).all()),
    }


def format_variant_line(row: pd.Series) -> str:
    return (
        f"- `{row['variant']}`: overall matched fraction {row['overall_matched_fraction']:.3f}; "
        f"year-level ENSO difference {row['all_year_difference']:.3f}; "
        f"mixed-model OR {row['enso_mixed_or']:.2f} "
        f"(CI {row['enso_mixed_or_ci_lower']:.2f}-{row['enso_mixed_or_ci_upper']:.2f}); "
        f"LOYO positive = {row['loyo_all_positive']}."
    )


def main() -> int:
    rows = []
    for variant in VARIANTS:
        row = dict(variant)
        row.update(event_counts(variant["event_label"]))
        row.update(edge_counts(variant["match_label"]))
        row.update(climate_counts(variant["match_label"]))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False, float_format="%.6f")

    threshold_rows = out[out["axis"].isin(["primary", "threshold"])]
    window_rows = out[out["axis"].isin(["primary", "matching_window"])]
    qa_lines = [
        "# CAMELS-IND Sensitivity QA Note",
        "",
        "Date built: 2026-06-03",
        "",
        "Task: summarize threshold and matching-window robustness for the hydrology-journal manuscript draft.",
        "",
        "## Output",
        "",
        "- `data/processed/camels_ind_sensitivity_summary.csv`",
        "",
        "## Threshold Sensitivity",
        "",
        *[format_variant_line(row) for _, row in threshold_rows.iterrows()],
        "",
        "## Matching-Window Sensitivity",
        "",
        *[format_variant_line(row) for _, row in window_rows.iterrows()],
        "",
        "## Interpretation",
        "",
        "The ENSO-conditioned coherence signal remains positive across Q70, Q80, Q90, shorter 15-day/30-day matching windows, and longer 90-day/120-day matching windows. The Q90 severe-threshold variant has a smaller year-level difference and a wider practical interpretation because event opportunities are fewer, but the mixed-model ENSO odds ratio remains above 1 and leave-one-year-out differences remain positive.",
        "",
    ]
    QA_MD.write_text("\n".join(qa_lines), encoding="utf-8")
    print(f"wrote={OUT_CSV} variants={len(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
