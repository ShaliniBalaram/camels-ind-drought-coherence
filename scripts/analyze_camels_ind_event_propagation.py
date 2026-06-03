#!/usr/bin/env python3
"""Analyze event-based CAMELS-IND event matching against human attributes and flash class."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
EDGE_CSV = ROOT / "data" / "processed" / "camels_ind_event_edge_metrics_q80.csv"
MATCHES_CSV = ROOT / "data" / "processed" / "camels_ind_event_matches_q80.csv"
EVENTS_CSV = ROOT / "data" / "processed" / "camels_ind_threshold_events_q80.csv"
ANTH_CSV = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient" / "attributes_csv" / "camels_ind_anth.csv"
OUT_CORR = ROOT / "data" / "processed" / "camels_ind_event_human_influence_spearman_q80.csv"
OUT_FLASH = ROOT / "data" / "processed" / "camels_ind_flash_slow_event_propagation_q80.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_event_human_flash_qa.md"

PREDICTORS = [
    "num_dams",
    "n_dams",
    "log1p_res_store_sum",
    "log1p_total_storage",
    "reservoir_index",
    "pop_density_2020",
    "pop_density_change_2000_2020",
    "urban_frac_change_1985_2005",
    "crops_frac_change_1985_2005",
]
METRICS = [
    "matched_fraction",
    "buffering_fraction_unmatched",
    "median_onset_lag_days",
    "median_mean_deficit_ratio_flow_normalized",
    "median_duration_ratio",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def to_float(value: str) -> float:
    if value is None or value == "":
        return math.nan
    return float(value)


def anth_by_gid() -> dict[str, dict[str, float]]:
    out = {}
    for row in read_csv(ANTH_CSV):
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
            "urban_frac_change_1985_2005": urban_2005 - urban_1985 if math.isfinite(urban_2005) and math.isfinite(urban_1985) else math.nan,
            "crops_frac_change_1985_2005": crops_2005 - crops_1985 if math.isfinite(crops_2005) and math.isfinite(crops_1985) else math.nan,
        }
    return out


def main() -> int:
    anth = anth_by_gid()
    edge_rows = read_csv(EDGE_CSV)
    corr_rows = []
    for metric in METRICS:
        for predictor in PREDICTORS:
            x = []
            y = []
            for row in edge_rows:
                gid = row["downstream_gauge_id"]
                pred = anth[gid][predictor]
                val = to_float(row[metric])
                if math.isfinite(pred) and math.isfinite(val):
                    x.append(pred)
                    y.append(val)
            if len(x) >= 10:
                rho, p = stats.spearmanr(x, y)
            else:
                rho, p = math.nan, math.nan
            corr_rows.append(
                {
                    "metric": metric,
                    "predictor": predictor,
                    "n": len(x),
                    "spearman_rho": "" if math.isnan(rho) else round(float(rho), 6),
                    "p_value": "" if math.isnan(p) else round(float(p), 6),
                }
            )

    with OUT_CORR.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(corr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(corr_rows)

    matches = read_csv(MATCHES_CSV)
    flash_groups = {}
    for flag, name in [("1", "flash"), ("0", "slow")]:
        subset = [r for r in matches if r["upstream_flash_flag"] == flag]
        matched = [r for r in subset if r["downstream_event_id"] != ""]
        lags = [to_float(r["onset_lag_days"]) for r in matched]
        sev_raw = [to_float(r["severity_ratio_downstream_upstream"]) for r in matched]
        sev_norm = [to_float(r["severity_ratio_flow_normalized_downstream_upstream"]) for r in matched]
        mean_def_norm = [to_float(r["mean_deficit_ratio_flow_normalized_downstream_upstream"]) for r in matched]
        dur = [to_float(r["duration_ratio_downstream_upstream"]) for r in matched]
        flash_groups[name] = {
            "event_class": name,
            "upstream_event_edges": len(subset),
            "matched_event_edges": len(matched),
            "matched_fraction": round(len(matched) / len(subset), 6) if subset else "",
            "median_onset_lag_days": round(float(np.nanmedian(lags)), 3) if lags else "",
            "median_severity_ratio_raw": round(float(np.nanmedian(sev_raw)), 6) if sev_raw else "",
            "median_severity_ratio_flow_normalized": round(float(np.nanmedian(sev_norm)), 6) if sev_norm else "",
            "median_mean_deficit_ratio_flow_normalized": round(float(np.nanmedian(mean_def_norm)), 6) if mean_def_norm else "",
            "median_duration_ratio": round(float(np.nanmedian(dur)), 6) if dur else "",
        }

    flash_rows = [flash_groups["flash"], flash_groups["slow"]]
    with OUT_FLASH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flash_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flash_rows)

    notable = [
        r for r in corr_rows
        if r["spearman_rho"] != "" and abs(float(r["spearman_rho"])) >= 0.25
    ]
    notable = sorted(notable, key=lambda r: abs(float(r["spearman_rho"])), reverse=True)

    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Event Human Influence and Flash QA Note",
                "",
                "Date built: 2026-06-03",
                "",
                "Tasks: C9.4 Analyze human-influence modification of event matching; C9.5 compare strict-flash and non-flash drought-event matching.",
                "",
                "## Method",
                "",
                "I joined downstream CAMELS-IND anthropogenic attributes to edge-level Q80 event-matching metrics and computed Spearman rank associations. I also summarized matched fraction, onset lag, flow-normalized mean-deficit ratio, and duration ratio for upstream events classified by the strict flash flag.",
                "",
                "## Outputs",
                "",
                "- `data/processed/camels_ind_event_human_influence_spearman_q80.csv`",
                "- `data/processed/camels_ind_flash_slow_event_propagation_q80.csv`",
                "",
                "## Strongest Human-Influence Screens",
                "",
            ]
            + [
                f"- `{r['metric']}` vs `{r['predictor']}`: rho {r['spearman_rho']}, p {r['p_value']}, n {r['n']}."
                for r in notable[:12]
            ]
            + ([] if notable else ["- No unadjusted edge-level anthropogenic screen reaches |rho| >= 0.25."])
            + [
                "",
                "## Flash vs Slow Summary",
                "",
            ]
            + [
                f"- `{r['event_class']}`: matched fraction {r['matched_fraction']}; median lag {r['median_onset_lag_days']} days; median flow-normalized mean-deficit ratio {r['median_mean_deficit_ratio_flow_normalized']}; event-edge opportunities {r['upstream_event_edges']}."
                for r in flash_rows
            ]
            + [
                "",
                "## Caution",
                "",
                "The original broad 28-day >=40 percentile flag classified most events as flash and is retained only as `flash_flag_broad_28d40` in the event table. The active `flash_flag` is stricter, but flash-versus-slow results should still be treated as sensitivity/exploratory until threshold and flash-definition robustness are complete.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"corr_rows={len(corr_rows)} notable_abs_ge_0.25={len(notable)}")
    for r in flash_rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
