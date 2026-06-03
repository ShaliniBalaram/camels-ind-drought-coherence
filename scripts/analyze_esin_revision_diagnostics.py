#!/usr/bin/env python3
"""Build compact diagnostics requested in the ESIN major-revision review."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_esin_revision_diagnostics_q80_qa.md"


def spearman_like(x: pd.Series, y: pd.Series) -> float:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 3:
        return np.nan
    return float(valid.iloc[:, 0].rank().corr(valid.iloc[:, 1].rank()))


def main() -> None:
    matches = pd.read_csv(OUT_DIR / "camels_ind_event_matches_climate_q80.csv")
    edges = pd.read_csv(OUT_DIR / "camels_ind_intervening_storage_edges_q80.csv")
    edge_metrics = pd.read_csv(OUT_DIR / "camels_ind_event_edge_metrics_q80.csv")

    matches["edge_id"] = (
        matches["upstream_gauge_id"].astype(str) + "_" + matches["downstream_gauge_id"].astype(str)
    )
    edge_metrics["edge_id"] = (
        edge_metrics["upstream_gauge_id"].astype(str)
        + "_"
        + edge_metrics["downstream_gauge_id"].astype(str)
    )

    lag = matches.loc[matches["matched"].astype(bool), "onset_lag_days"].dropna()
    lag_summary = pd.DataFrame(
        [
            {
                "matched_events_with_lag": int(len(lag)),
                "mean_lag_days": lag.mean(),
                "sd_lag_days": lag.std(ddof=1),
                "median_lag_days": lag.median(),
                "q05_lag_days": lag.quantile(0.05),
                "q25_lag_days": lag.quantile(0.25),
                "q75_lag_days": lag.quantile(0.75),
                "q95_lag_days": lag.quantile(0.95),
                "min_lag_days": lag.min(),
                "max_lag_days": lag.max(),
                "n_lag_gt20_days": int((lag > 20).sum()),
                "fraction_lag_gt20_days": float((lag > 20).mean()),
                "n_lag_20_to_40_days": int(((lag >= 20) & (lag <= 40)).sum()),
                "fraction_lag_20_to_40_days": float(((lag >= 20) & (lag <= 40)).mean()),
            }
        ]
    )
    lag_summary.to_csv(OUT_DIR / "camels_ind_revision_lag_tail_summary_q80.csv", index=False)

    method_counts = (
        matches["match_method"]
        .value_counts()
        .rename_axis("match_method")
        .reset_index(name="event_edge_opportunities")
    )
    method_counts["fraction"] = method_counts["event_edge_opportunities"] / len(matches)
    method_counts.to_csv(OUT_DIR / "camels_ind_revision_match_method_counts_q80.csv", index=False)

    matched = matches[matches["matched"].astype(bool) & matches["onset_lag_days"].notna()].copy()
    edge_lag = (
        matched.groupby("edge_id")
        .agg(
            matched_events_with_lag=("onset_lag_days", "size"),
            median_lag_days=("onset_lag_days", "median"),
            mean_lag_days=("onset_lag_days", "mean"),
            fraction_lag_gt20_days=("onset_lag_days", lambda s: float((s > 20).mean())),
            fraction_lag_20_to_40_days=("onset_lag_days", lambda s: float(((s >= 20) & (s <= 40)).mean())),
        )
        .reset_index()
        .merge(
            edges[
                [
                    "edge_id",
                    "interv_DOR",
                    "area_ratio",
                    "bfi_d",
                    "path_proxy_km",
                    "interv_storage_mcm",
                    "interv_dams",
                ]
            ],
            on="edge_id",
            how="left",
        )
        .merge(
            edge_metrics[["edge_id", "matched_fraction", "buffering_fraction_unmatched"]],
            on="edge_id",
            how="left",
        )
    )
    edge_lag.to_csv(OUT_DIR / "camels_ind_revision_lag_tail_by_edge_q80.csv", index=False)

    corr_rows = []
    for predictor in [
        "interv_DOR",
        "area_ratio",
        "bfi_d",
        "path_proxy_km",
        "interv_storage_mcm",
        "interv_dams",
        "matched_fraction",
    ]:
        valid = edge_lag[["fraction_lag_gt20_days", predictor]].dropna()
        corr_rows.append(
            {
                "lag_tail_metric": "fraction_lag_gt20_days",
                "predictor": predictor,
                "n_edges": int(len(valid)),
                "spearman_rho": spearman_like(valid["fraction_lag_gt20_days"], valid[predictor]),
                "pearson_r": float(valid["fraction_lag_gt20_days"].corr(valid[predictor]))
                if len(valid) >= 3
                else np.nan,
            }
        )
    pd.DataFrame(corr_rows).to_csv(
        OUT_DIR / "camels_ind_revision_lag_tail_edge_correlations_q80.csv", index=False
    )

    dor = matches.merge(edges[["edge_id", "interv_DOR"]], on="edge_id", how="left")
    thresholds = {
        "all_edges": np.inf,
        "low_DOR_half": float(dor["interv_DOR"].median()),
        "low_DOR_tercile": float(dor["interv_DOR"].quantile(1 / 3)),
    }
    sensitivity_rows = []
    for subset, threshold in thresholds.items():
        sub = dor.copy() if np.isinf(threshold) else dor[dor["interv_DOR"] <= threshold].copy()
        grouped = sub.groupby("monsoon_suppressing_year")["matched"].agg(["count", "sum", "mean"])
        for suppressing_value, label in [(1, "monsoon_suppressing"), (0, "non_suppressing")]:
            if suppressing_value in grouped.index:
                row = grouped.loc[suppressing_value]
                sensitivity_rows.append(
                    {
                        "subset": subset,
                        "interv_DOR_threshold": "" if np.isinf(threshold) else threshold,
                        "climate_group": label,
                        "event_edge_opportunities": int(row["count"]),
                        "matched_event_edges": int(row["sum"]),
                        "matched_fraction": float(row["mean"]),
                    }
                )
        if {0, 1}.issubset(set(grouped.index)):
            sensitivity_rows.append(
                {
                    "subset": subset,
                    "interv_DOR_threshold": "" if np.isinf(threshold) else threshold,
                    "climate_group": "difference_suppressing_minus_non",
                    "event_edge_opportunities": int(grouped.loc[1, "count"] + grouped.loc[0, "count"]),
                    "matched_event_edges": int(grouped.loc[1, "sum"] + grouped.loc[0, "sum"]),
                    "matched_fraction": float(grouped.loc[1, "mean"] - grouped.loc[0, "mean"]),
                }
            )
    pd.DataFrame(sensitivity_rows).to_csv(
        OUT_DIR / "camels_ind_revision_low_dor_enso_sensitivity_q80.csv", index=False
    )

    annual = (
        matches.groupby("monsoon_year")["matched"]
        .agg(event_edge_opportunities="count", matched_event_edges="sum", matched_fraction="mean")
        .reset_index()
    )
    annual["decade"] = (annual["monsoon_year"] // 10) * 10
    decade = (
        annual.groupby("decade")
        .agg(
            years=("monsoon_year", "count"),
            event_edge_opportunities=("event_edge_opportunities", "sum"),
            matched_event_edges=("matched_event_edges", "sum"),
            mean_annual_matched_fraction=("matched_fraction", "mean"),
        )
        .reset_index()
    )
    slope, intercept = np.polyfit(annual["monsoon_year"], annual["matched_fraction"], 1)
    decade["annual_linear_slope_per_year"] = slope
    decade["annual_linear_slope_per_decade"] = slope * 10
    decade.to_csv(OUT_DIR / "camels_ind_revision_decade_trend_q80.csv", index=False)

    edge_catalogue = edges[
        [
            "edge_id",
            "upstream_gauge_id",
            "downstream_gauge_id",
            "upstream_basin",
            "downstream_basin",
            "upstream_area_km2",
            "downstream_area_km2",
            "area_ratio",
            "path_proxy_km",
            "interv_DOR",
            "interv_storage_mcm",
            "interv_dams",
            "matched_fraction",
            "buffering_fraction_unmatched",
            "median_onset_lag_days",
        ]
    ].copy()
    edge_catalogue.to_csv(OUT_DIR / "camels_ind_revision_edge_catalogue_q80.csv", index=False)

    QA_MD.write_text(
        "\n".join(
            [
                "# ESIN Major-Revision Diagnostics QA",
                "",
                "Generated compact diagnostics requested by the ESIN major-revision review.",
                "",
                f"- Matched events with lag: {int(lag_summary.loc[0, 'matched_events_with_lag'])}.",
                (
                    "- Lag summary: median "
                    f"{lag_summary.loc[0, 'median_lag_days']:.1f} days, mean "
                    f"{lag_summary.loc[0, 'mean_lag_days']:.2f} days, SD "
                    f"{lag_summary.loc[0, 'sd_lag_days']:.2f} days, "
                    f"{lag_summary.loc[0, 'n_lag_gt20_days']} events with lag >20 days."
                ),
                "- Low-DOR ENSO sensitivity, decade summaries, lag-tail edge correlations, and edge catalogue written to `data/processed`.",
                "- No naturalized-flow or stakeholder-validation products are created by this diagnostic script.",
                "",
                "Outputs:",
                "- `data/processed/camels_ind_revision_lag_tail_summary_q80.csv`",
                "- `data/processed/camels_ind_revision_match_method_counts_q80.csv`",
                "- `data/processed/camels_ind_revision_lag_tail_by_edge_q80.csv`",
                "- `data/processed/camels_ind_revision_lag_tail_edge_correlations_q80.csv`",
                "- `data/processed/camels_ind_revision_low_dor_enso_sensitivity_q80.csv`",
                "- `data/processed/camels_ind_revision_decade_trend_q80.csv`",
                "- `data/processed/camels_ind_revision_edge_catalogue_q80.csv`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
