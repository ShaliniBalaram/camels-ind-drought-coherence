#!/usr/bin/env python3
"""Screen CAMELS-IND propagation metrics against anthropogenic attributes."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
ANTH_CSV = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient" / "attributes_csv" / "camels_ind_anth.csv"
ONSET_CSV = ROOT / "data" / "processed" / "camels_ind_onset_lag_metrics.csv"
MONTHLY_CSV = ROOT / "data" / "processed" / "camels_ind_observed_naturalised_divergence.csv"
OUT_CSV = ROOT / "data" / "processed" / "camels_ind_anthropogenic_spearman.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_anthropogenic_links_qa.md"

PREDICTORS = [
    "num_dams",
    "n_dams",
    "log1p_res_store_sum",
    "log1p_total_storage",
    "reservoir_index",
    "pop_density_2020",
    "pop_density_change_2000_2020",
    "urban_frac_2005",
    "urban_frac_change_1985_2005",
    "crops_frac_2005",
    "crops_frac_change_1985_2005",
]


def to_float(value: str) -> float:
    if value is None or value == "":
        return math.nan
    return float(value)


def read_anth() -> dict[str, dict[str, float]]:
    out = {}
    with ANTH_CSV.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            gid = str(int(row["gauge_id"]))
            res_store = to_float(row["res_store_sum"])
            total_storage = to_float(row["total_storage"])
            pop_2000 = to_float(row["pop_density_2000"])
            pop_2020 = to_float(row["pop_density_2020"])
            urban_1985 = to_float(row["urban_frac_1985"])
            urban_2005 = to_float(row["urban_frac_2005"])
            crops_1985 = to_float(row["crops_frac_1985"])
            crops_2005 = to_float(row["crops_frac_2005"])
            out[gid] = {
                "num_dams": to_float(row["num_dams"]),
                "n_dams": to_float(row["n_dams"]),
                "log1p_res_store_sum": math.log1p(max(0.0, res_store)) if math.isfinite(res_store) else math.nan,
                "log1p_total_storage": math.log1p(max(0.0, total_storage)) if math.isfinite(total_storage) else math.nan,
                "reservoir_index": to_float(row["reservoir_index"]),
                "pop_density_2020": pop_2020,
                "pop_density_change_2000_2020": pop_2020 - pop_2000 if math.isfinite(pop_2020) and math.isfinite(pop_2000) else math.nan,
                "urban_frac_2005": urban_2005,
                "urban_frac_change_1985_2005": urban_2005 - urban_1985 if math.isfinite(urban_2005) and math.isfinite(urban_1985) else math.nan,
                "crops_frac_2005": crops_2005,
                "crops_frac_change_1985_2005": crops_2005 - crops_1985 if math.isfinite(crops_2005) and math.isfinite(crops_1985) else math.nan,
            }
    return out


def add_corr(rows: list[dict[str, object]], metric_group: str, metric_name: str, scale: str, values: list[tuple[str, float]], anth: dict[str, dict[str, float]]) -> None:
    for predictor in PREDICTORS:
        x = []
        y = []
        for downstream_gid, metric_value in values:
            pred = anth[downstream_gid][predictor]
            if math.isfinite(pred) and math.isfinite(metric_value):
                x.append(pred)
                y.append(metric_value)
        if len(x) < 10:
            rho = math.nan
            p = math.nan
        else:
            rho, p = stats.spearmanr(x, y)
        rows.append(
            {
                "metric_group": metric_group,
                "metric": metric_name,
                "scale": scale,
                "predictor": predictor,
                "n": len(x),
                "spearman_rho": "" if math.isnan(rho) else round(float(rho), 6),
                "p_value": "" if math.isnan(p) else round(float(p), 6),
            }
        )


def main() -> int:
    anth = read_anth()
    corr_rows = []

    with ONSET_CSV.open("r", newline="", encoding="utf-8") as handle:
        onset_rows = [r for r in csv.DictReader(handle) if r["source"] == "observed"]
    for scale in ["30", "90"]:
        subset = [r for r in onset_rows if r["scale_days"] == scale]
        add_corr(
            corr_rows,
            "daily_onset",
            "conditional_probability_1_30d",
            f"{scale}d",
            [(r["downstream_gauge_id"], to_float(r["conditional_probability_1_30d"])) for r in subset],
            anth,
        )
        add_corr(
            corr_rows,
            "daily_onset",
            "median_lag_days",
            f"{scale}d",
            [(r["downstream_gauge_id"], to_float(r["median_lag_days"])) for r in subset],
            anth,
        )
        add_corr(
            corr_rows,
            "daily_onset",
            "downstream_already_drought_fraction",
            f"{scale}d",
            [(r["downstream_gauge_id"], to_float(r["downstream_already_drought_fraction"])) for r in subset],
            anth,
        )

    with MONTHLY_CSV.open("r", newline="", encoding="utf-8") as handle:
        monthly_rows = list(csv.DictReader(handle))
    for scale in ["1mo", "3mo"]:
        subset = [r for r in monthly_rows if r["scale"] == scale]
        add_corr(
            corr_rows,
            "monthly_observed_naturalised",
            "observed_minus_naturalised_lag_probability",
            scale,
            [(r["downstream_gauge_id"], to_float(r["observed_minus_naturalised_lag_probability"])) for r in subset],
            anth,
        )
        add_corr(
            corr_rows,
            "monthly_observed_naturalised",
            "zero_lag_adjusted_divergence",
            scale,
            [(r["downstream_gauge_id"], to_float(r["zero_lag_adjusted_divergence"])) for r in subset],
            anth,
        )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(corr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(corr_rows)

    notable = [
        r for r in corr_rows
        if r["spearman_rho"] != "" and abs(float(r["spearman_rho"])) >= 0.25
    ]
    notable_sorted = sorted(notable, key=lambda r: abs(float(r["spearman_rho"])), reverse=True)[:12]

    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Anthropogenic Link QA Note",
                "",
                "Date built: 2026-06-02",
                "",
                "Task: C8.8 Join CAMELS-IND anthropogenic attributes and test whether propagation divergence/onset lag co-varies with dams, storage, utilisation, population, and land-use change.",
                "",
                "## Method",
                "",
                "I joined downstream-catchment anthropogenic attributes to each direct nested edge and computed Spearman rank correlations with observed daily onset metrics and monthly observed-minus-naturalised divergence metrics. This is a screening association analysis, not a causal attribution model.",
                "",
                "## Output",
                "",
                "- `data/processed/camels_ind_anthropogenic_spearman.csv`",
                "",
                "## Strongest Absolute Associations",
                "",
            ]
            + [
                f"- `{r['metric_group']}` `{r['metric']}` `{r['scale']}` vs `{r['predictor']}`: rho {r['spearman_rho']}, p {r['p_value']}, n {r['n']}."
                for r in notable_sorted
            ]
            + [
                "",
                "## Caution",
                "",
                "Correlations are unadjusted and many predictors are mutually related. Treat them as prioritization for modelling and figures, not final inference by themselves.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"rows={len(corr_rows)} notable_abs_ge_0.25={len(notable)}")
    for r in notable_sorted[:6]:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
