#!/usr/bin/env python3
"""Compare CAMELS-IND monthly observed and Chuphal-Mishra naturalised propagation."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "archive" / "non_camels_main_cleanup_2026-06-03"
CAMELS = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient"
OBS_DAILY = CAMELS / "streamflow_timeseries" / "streamflow_observed.csv"
INV_CSV = ROOT / "data" / "processed" / "camels_ind_domain_inventory.csv"
EDGES_CSV = ROOT / "data" / "processed" / "camels_ind_direct_nested_edges.csv"
NAT_SSI_NC = SUPPORT / "data" / "processed" / "ssi_pfaf_453_454_gringorten.nc"
OBS_MONTHLY_SSI = ROOT / "data" / "processed" / "camels_ind_monthly_observed_ssi.csv"
OUT_CSV = ROOT / "data" / "processed" / "camels_ind_observed_naturalised_divergence.csv"
SUMMARY_CSV = ROOT / "data" / "processed" / "camels_ind_observed_naturalised_summary.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_observed_naturalised_monthly_qa.md"

FILL = -9999.0
Z = 1.96


def gringorten(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    mask = np.isfinite(values)
    n = int(mask.sum())
    if n < 10:
        return out
    ranks = stats.rankdata(values[mask], method="average")
    probs = (ranks - 0.44) / (n + 0.12)
    out[mask] = stats.norm.ppf(probs)
    return out


def monthly_observed_ssi() -> tuple[np.ndarray, list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    raw = pd.read_csv(OBS_DAILY)
    dates = pd.to_datetime(raw[["year", "month", "day"]])
    gauge_ids = [c for c in raw.columns if c not in {"year", "month", "day"}]
    flow = raw[gauge_ids].apply(pd.to_numeric, errors="coerce")
    ym = raw["year"] * 100 + raw["month"]
    days_per_month = dates.groupby(ym).size()
    counts = flow.notna().groupby(ym).sum()
    sums = flow.groupby(ym).sum(min_count=1)
    complete = counts.eq(days_per_month, axis=0)
    monthly = sums.where(complete)
    yyyymm = monthly.index.to_numpy(dtype=int)
    months = yyyymm % 100

    accum = {
        "1mo": monthly,
        "3mo": monthly.rolling(3, min_periods=3).sum(),
    }
    ssi = {}
    drought = {}
    for scale, df in accum.items():
        z = pd.DataFrame(np.nan, index=df.index, columns=gauge_ids, dtype=float)
        for month in range(1, 13):
            idx = np.flatnonzero(months == month)
            values = df.iloc[idx].to_numpy(dtype=float)
            z.iloc[idx, :] = np.apply_along_axis(gringorten, 0, values)
        ssi[scale] = z.to_numpy(dtype=float)
        drought[scale] = ssi[scale] < -1.0
        drought[scale][~np.isfinite(ssi[scale])] = False

    out = pd.DataFrame({"date_yyyymm": yyyymm})
    for scale in ["1mo", "3mo"]:
        for j, gid in enumerate(gauge_ids):
            out[f"ssi_{scale}_{gid}"] = ssi[scale][:, j]
    out.to_csv(OBS_MONTHLY_SSI, index=False, na_rep="", float_format="%.6f")
    return yyyymm, gauge_ids, ssi, drought


def read_inventory() -> dict[str, dict[str, str]]:
    with INV_CSV.open("r", newline="", encoding="utf-8") as handle:
        return {row["gauge_id"]: row for row in csv.DictReader(handle)}


def read_edges() -> list[dict[str, str]]:
    with EDGES_CSV.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def naturalised_drought(yyyymm: np.ndarray, inventory: dict[str, dict[str, str]]) -> dict[str, dict[str, np.ndarray]]:
    wanted_seg = {int(row["nearest_chuphal_seg_id"]) for row in inventory.values()}
    out = {scale: {} for scale in ["1mo", "3mo"]}
    with Dataset(NAT_SSI_NC, "r") as ds:
        seg_ids = np.asarray(ds.variables["seg_id"][:], dtype=int)
        time = np.asarray(ds.variables["time_yyyymm"][:], dtype=int)
        time_idx = {int(t): i for i, t in enumerate(time)}
        selected_time_idx = [time_idx[int(t)] for t in yyyymm]
        seg_idx = {int(seg): i for i, seg in enumerate(seg_ids) if int(seg) in wanted_seg}
        for scale in ["1mo", "3mo"]:
            data = ds.variables[f"ssi_{scale}_full"][:, selected_time_idx]
            if hasattr(data, "filled"):
                data = data.filled(FILL)
            data = np.asarray(data, dtype=float)
            for gid, row in inventory.items():
                idx = seg_idx[int(row["nearest_chuphal_seg_id"])]
                ssi = data[idx, :]
                out[scale][gid] = np.isfinite(ssi) & (ssi != FILL) & (ssi < -1.0)
    return out


def downstream_within_lags(downstream: np.ndarray, lags=(1, 2, 3)) -> np.ndarray:
    out = np.zeros_like(downstream, dtype=bool)
    for lag in lags:
        shifted = np.zeros_like(downstream, dtype=bool)
        shifted[:-lag] = downstream[lag:]
        out |= shifted
    return out


def probability(upstream: np.ndarray, downstream: np.ndarray, opportunity: np.ndarray, zero: bool = False) -> tuple[int, int, float, float, float]:
    up = upstream & opportunity
    possible = downstream if zero else downstream_within_lags(downstream)
    n = int(np.count_nonzero(up))
    successes = int(np.count_nonzero(up & possible))
    if n == 0:
        return n, successes, math.nan, math.nan, math.nan
    p = successes / n
    denom = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    margin = Z * math.sqrt((p * (1 - p) + Z * Z / (4 * n)) / n) / denom
    return n, successes, p, max(0.0, center - margin), min(1.0, center + margin)


def main() -> int:
    yyyymm, gauge_ids, obs_ssi, obs_drought = monthly_observed_ssi()
    gauge_index = {gid: i for i, gid in enumerate(gauge_ids)}
    inventory = read_inventory()
    edges = read_edges()
    nat_drought = naturalised_drought(yyyymm, inventory)

    rows = []
    for edge in edges:
        u = edge["upstream_gauge_id"]
        v = edge["downstream_gauge_id"]
        ui = gauge_index[u]
        vi = gauge_index[v]
        for scale in ["1mo", "3mo"]:
            opportunity = np.isfinite(obs_ssi[scale][:, ui]) & np.isfinite(obs_ssi[scale][:, vi])
            obs_up = obs_drought[scale][:, ui] & opportunity
            obs_down = obs_drought[scale][:, vi] & opportunity
            nat_up = nat_drought[scale][u] & opportunity
            nat_down = nat_drought[scale][v] & opportunity
            obs_n, obs_s, obs_p, obs_lo, obs_hi = probability(obs_up, obs_down, opportunity)
            nat_n, nat_s, nat_p, nat_lo, nat_hi = probability(nat_up, nat_down, opportunity)
            obs_z_n, obs_z_s, obs_z_p, _, _ = probability(obs_up, obs_down, opportunity, zero=True)
            nat_z_n, nat_z_s, nat_z_p, _, _ = probability(nat_up, nat_down, opportunity, zero=True)
            divergence = obs_p - nat_p if not math.isnan(obs_p) and not math.isnan(nat_p) else math.nan
            adjusted = (obs_p - obs_z_p) - (nat_p - nat_z_p) if not any(math.isnan(x) for x in [obs_p, obs_z_p, nat_p, nat_z_p]) else math.nan
            rows.append(
                {
                    "scale": scale,
                    "upstream_gauge_id": u,
                    "downstream_gauge_id": v,
                    "opportunity_months": int(np.count_nonzero(opportunity)),
                    "observed_upstream_drought_months": obs_n,
                    "observed_success_months": obs_s,
                    "observed_lag_1_3_probability": "" if math.isnan(obs_p) else round(obs_p, 6),
                    "observed_wilson_low": "" if math.isnan(obs_lo) else round(obs_lo, 6),
                    "observed_wilson_high": "" if math.isnan(obs_hi) else round(obs_hi, 6),
                    "naturalised_upstream_drought_months": nat_n,
                    "naturalised_success_months": nat_s,
                    "naturalised_lag_1_3_probability": "" if math.isnan(nat_p) else round(nat_p, 6),
                    "naturalised_wilson_low": "" if math.isnan(nat_lo) else round(nat_lo, 6),
                    "naturalised_wilson_high": "" if math.isnan(nat_hi) else round(nat_hi, 6),
                    "observed_zero_lag_probability": "" if math.isnan(obs_z_p) else round(obs_z_p, 6),
                    "naturalised_zero_lag_probability": "" if math.isnan(nat_z_p) else round(nat_z_p, 6),
                    "observed_minus_naturalised_lag_probability": "" if math.isnan(divergence) else round(divergence, 6),
                    "zero_lag_adjusted_divergence": "" if math.isnan(adjusted) else round(adjusted, 6),
                    "upstream_nearest_chuphal_seg_id": inventory[u]["nearest_chuphal_seg_id"],
                    "downstream_nearest_chuphal_seg_id": inventory[v]["nearest_chuphal_seg_id"],
                    "upstream_basin": edge["upstream_basin"],
                    "downstream_basin": edge["downstream_basin"],
                }
            )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for scale in ["1mo", "3mo"]:
        subset = [r for r in rows if r["scale"] == scale]
        divs = [float(r["observed_minus_naturalised_lag_probability"]) for r in subset if r["observed_minus_naturalised_lag_probability"] != ""]
        adjusted = [float(r["zero_lag_adjusted_divergence"]) for r in subset if r["zero_lag_adjusted_divergence"] != ""]
        summary_rows.append(
            {
                "scale": scale,
                "edges": len(subset),
                "median_observed_minus_naturalised_lag_probability": round(float(np.median(divs)), 6),
                "mean_observed_minus_naturalised_lag_probability": round(float(np.mean(divs)), 6),
                "median_zero_lag_adjusted_divergence": round(float(np.median(adjusted)), 6),
                "mean_zero_lag_adjusted_divergence": round(float(np.mean(adjusted)), 6),
            }
        )

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Observed-Naturalised Monthly QA Note",
                "",
                "Date built: 2026-06-02",
                "",
                "Task: C8.7 Aggregate CAMELS-IND daily flow to monthly and compare observed versus Chuphal-Mishra naturalised propagation at matched outlets.",
                "",
                "## Method",
                "",
                "CAMELS-IND observed daily streamflow was aggregated to calendar-month sums only for complete observed months. I computed monthly 1-month and 3-month Gringorten SSI by gauge and calendar month. I then compared lag 1-3 month propagation probabilities on CAMELS-IND direct nested edges against Chuphal-Mishra naturalised SSI at each gauge's nearest matched reach over 1980-2020 observed-data opportunity months.",
                "",
                "## Outputs",
                "",
                "- `data/processed/camels_ind_monthly_observed_ssi.csv`",
                "- `data/processed/camels_ind_observed_naturalised_divergence.csv`",
                "- `data/processed/camels_ind_observed_naturalised_summary.csv`",
                "",
                "## Summary",
                "",
            ]
            + [
                f"- `{row['scale']}`: edges {row['edges']}; median observed-minus-naturalised lag probability {row['median_observed_minus_naturalised_lag_probability']}; median zero-lag-adjusted divergence {row['median_zero_lag_adjusted_divergence']}."
                for row in summary_rows
            ]
            + [
                "",
                "## Caution",
                "",
                "This is a monthly, matched-outlet contrast and should not be merged with the daily onset-lag metric. It is retained as a separate observed-versus-naturalised branch.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"rows={len(rows)}")
    for row in summary_rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
