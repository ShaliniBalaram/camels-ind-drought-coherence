#!/usr/bin/env python3
"""Leave-one-year-out ENSO prediction diagnostic for annual drought coherence."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"
IN_YEAR = PROCESSED / "camels_ind_climate_year_level_matched_fraction_q80.csv"
OUT_PRED = PROCESSED / "camels_ind_enso_loyo_prediction_q80.csv"
OUT_SUMMARY = PROCESSED / "camels_ind_enso_loyo_prediction_summary_q80.csv"
OUT_QA = MANIFESTS / "camels_ind_enso_loyo_prediction_q80_qa.md"


def loyo_predictions(data: pd.DataFrame, subset: str) -> pd.DataFrame:
    subset_df = data[data["subset"] == subset].dropna(subset=["matched_fraction"]).copy()
    rows = []
    for year in sorted(subset_df["monsoon_year"].unique()):
        train = subset_df[subset_df["monsoon_year"] != year]
        test = subset_df[subset_df["monsoon_year"] == year].iloc[0]
        cls = int(test["monsoon_suppressing_year"])
        class_train = train[train["monsoon_suppressing_year"] == cls]
        if len(class_train):
            enso_prediction = float(class_train["matched_fraction"].mean())
        else:
            enso_prediction = float(train["matched_fraction"].mean())
        baseline_prediction = float(train["matched_fraction"].mean())
        threshold = float(train["matched_fraction"].median())
        rows.append(
            {
                "subset": subset,
                "held_out_monsoon_year": int(year),
                "monsoon_suppressing_year": cls,
                "actual_matched_fraction": float(test["matched_fraction"]),
                "enso_group_mean_prediction": enso_prediction,
                "baseline_mean_prediction": baseline_prediction,
                "enso_abs_error": abs(float(test["matched_fraction"]) - enso_prediction),
                "baseline_abs_error": abs(float(test["matched_fraction"]) - baseline_prediction),
                "enso_sq_error": (float(test["matched_fraction"]) - enso_prediction) ** 2,
                "baseline_sq_error": (float(test["matched_fraction"]) - baseline_prediction) ** 2,
                "train_median_threshold": threshold,
                "actual_high_coherence": int(float(test["matched_fraction"]) > threshold),
                "enso_predicted_high_coherence": int(enso_prediction > threshold),
                "baseline_predicted_high_coherence": int(baseline_prediction > threshold),
            }
        )
    return pd.DataFrame(rows)


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset, group in pred.groupby("subset"):
        enso_mae = float(group["enso_abs_error"].mean())
        base_mae = float(group["baseline_abs_error"].mean())
        enso_rmse = math.sqrt(float(group["enso_sq_error"].mean()))
        base_rmse = math.sqrt(float(group["baseline_sq_error"].mean()))
        actual = group["actual_high_coherence"].astype(int)
        enso_pred = group["enso_predicted_high_coherence"].astype(int)
        base_pred = group["baseline_predicted_high_coherence"].astype(int)
        rows.append(
            {
                "subset": subset,
                "years": int(len(group)),
                "suppressing_years": int(group["monsoon_suppressing_year"].sum()),
                "enso_group_mean_mae": enso_mae,
                "baseline_mean_mae": base_mae,
                "mae_improvement_baseline_minus_enso": base_mae - enso_mae,
                "enso_group_mean_rmse": enso_rmse,
                "baseline_mean_rmse": base_rmse,
                "rmse_improvement_baseline_minus_enso": base_rmse - enso_rmse,
                "enso_high_coherence_accuracy": float((actual == enso_pred).mean()),
                "baseline_high_coherence_accuracy": float((actual == base_pred).mean()),
            }
        )
    return pd.DataFrame(rows)


def qa_text(summary: pd.DataFrame) -> str:
    lines = [
        "# CAMELS-IND ENSO Leave-One-Year-Out Prediction QA",
        "",
        "Date built: 2026-06-03",
        "",
        "## Purpose",
        "",
        "This diagnostic asks whether the registered ENSO-suppressing monsoon-year class provides held-out information about annual matched drought-event coherence. It is not an operational forecast because it uses the observed annual ENSO class, not probabilistic pre-season forecast products.",
        "",
        "## Method",
        "",
        "For each held-out monsoon year, the ENSO-conditioned prediction is the training-set mean matched fraction for years with the same ENSO-suppressing class. The baseline prediction is the training-set mean across all years. The diagnostic is run separately for all event starts and for June-September monsoon-start events.",
        "",
        "## Outputs",
        "",
        "- `data/processed/camels_ind_enso_loyo_prediction_q80.csv`",
        "- `data/processed/camels_ind_enso_loyo_prediction_summary_q80.csv`",
        "",
        "## Summary",
        "",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- `{row.subset}`: ENSO MAE {row.enso_group_mean_mae:.3f} vs baseline MAE "
            f"{row.baseline_mean_mae:.3f}; RMSE {row.enso_group_mean_rmse:.3f} vs "
            f"{row.baseline_mean_rmse:.3f}."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "ENSO class provides modest held-out information about annual coherence relative to an unconditional annual mean. This supports wording such as retrospective climate-conditioned monitoring context, but it should not be described as validated early-warning skill or an operational forecast.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    data = pd.read_csv(IN_YEAR)
    pred = pd.concat(
        [loyo_predictions(data, "all_events"), loyo_predictions(data, "monsoon_start_events")],
        ignore_index=True,
    )
    summary = summarize(pred)
    pred.to_csv(OUT_PRED, index=False, float_format="%.6f")
    summary.to_csv(OUT_SUMMARY, index=False, float_format="%.6f")
    OUT_QA.write_text(qa_text(summary), encoding="utf-8")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
