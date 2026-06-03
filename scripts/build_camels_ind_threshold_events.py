#!/usr/bin/env python3
"""Build CAMELS-IND daily threshold-level streamflow drought events."""

from __future__ import annotations

import csv
import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CAMELS = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient"
OBS_CSV = CAMELS / "streamflow_timeseries" / "streamflow_observed.csv"
HYDRO_CSV = CAMELS / "attributes_csv" / "camels_ind_hydro.csv"

WINDOW_HALF_WIDTH = 15
LOW_FLOW_NONEXCEEDANCE = 0.20
FLASH_PREVIOUS_DAYS = 28
FLASH_PREVIOUS_PERCENTILE = 40.0
STRICT_FLASH_PREVIOUS_DAYS = 21
STRICT_FLASH_PREVIOUS_PERCENTILE = 60.0
STRICT_FLASH_ONSET_PERCENTILE = 10.0
MIN_DURATION_DAYS = 15
POOL_GAP_DAYS = 5


def output_paths(label: str) -> tuple[Path, Path, Path, Path]:
    return (
        ROOT / "data" / "processed" / f"camels_ind_threshold_events_{label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_threshold_event_state_{label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_daily_thresholds_{label}.csv",
        ROOT / "data" / "manifests" / f"camels_ind_threshold_events_{label}_qa.md",
    )


@dataclass
class RawRun:
    start_idx: int
    end_idx: int


def circular_doy_distance(a: int, b: np.ndarray) -> np.ndarray:
    diff = np.abs(b - a)
    return np.minimum(diff, 366 - diff)


def compute_thresholds(
    flow: pd.DataFrame,
    doy: np.ndarray,
    gauge_ids: list[str],
    low_flow_nonexceedance: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    values = flow.to_numpy(dtype=float)
    thresholds = np.full(values.shape, np.nan, dtype=float)
    percentiles = np.full(values.shape, np.nan, dtype=float)
    for j, gid in enumerate(gauge_ids):
        series = values[:, j]
        valid = np.isfinite(series)
        for d in range(1, 367):
            sample_mask = valid & (circular_doy_distance(d, doy) <= WINDOW_HALF_WIDTH)
            sample = series[sample_mask]
            if len(sample) < 10:
                continue
            threshold = float(np.nanpercentile(sample, low_flow_nonexceedance * 100))
            idx = np.flatnonzero(doy == d)
            thresholds[idx, j] = threshold
            ranks = np.searchsorted(np.sort(sample), series[idx], side="right")
            percentiles[idx, j] = 100.0 * ranks / len(sample)
    return (
        pd.DataFrame(thresholds, index=flow.index, columns=gauge_ids),
        pd.DataFrame(percentiles, index=flow.index, columns=gauge_ids),
    )


def raw_runs(mask: np.ndarray) -> list[RawRun]:
    runs = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            runs.append(RawRun(start, i - 1))
            start = None
    if start is not None:
        runs.append(RawRun(start, len(mask) - 1))
    return runs


def pool_runs(runs: list[RawRun], observed: np.ndarray) -> list[RawRun]:
    if not runs:
        return []
    pooled = [runs[0]]
    for run in runs[1:]:
        prev = pooled[-1]
        gap_slice = slice(prev.end_idx + 1, run.start_idx)
        gap_observed = int(np.count_nonzero(observed[gap_slice]))
        if gap_observed <= POOL_GAP_DAYS:
            pooled[-1] = RawRun(prev.start_idx, run.end_idx)
        else:
            pooled.append(run)
    return pooled


def event_rows_for_gauge(
    gid: str,
    dates: pd.Series,
    flow: np.ndarray,
    threshold: np.ndarray,
    percentile: np.ndarray,
    q_mean_cms: float,
    event_label: str,
) -> tuple[list[dict[str, object]], np.ndarray]:
    observed = np.isfinite(flow) & np.isfinite(threshold)
    drought = observed & (flow < threshold)
    event_id = np.full(flow.shape, "", dtype=object)
    rows = []
    pooled = pool_runs(raw_runs(drought), observed)
    kept = 0
    for run in pooled:
        idxs = np.arange(run.start_idx, run.end_idx + 1)
        drought_idxs = idxs[drought[idxs]]
        duration = len(drought_idxs)
        if duration < MIN_DURATION_DAYS:
            continue
        kept += 1
        eid = f"{gid}_{event_label}_{kept:04d}"
        event_id[drought_idxs] = eid
        deficits = threshold[drought_idxs] - flow[drought_idxs]
        prior_28 = percentile[max(0, run.start_idx - FLASH_PREVIOUS_DAYS):run.start_idx]
        prior_21 = percentile[max(0, run.start_idx - STRICT_FLASH_PREVIOUS_DAYS):run.start_idx]
        prior_14 = percentile[max(0, run.start_idx - 14):run.start_idx]
        max_prior_28 = float(np.nanmax(prior_28)) if len(prior_28[np.isfinite(prior_28)]) else math.nan
        max_prior_21 = float(np.nanmax(prior_21)) if len(prior_21[np.isfinite(prior_21)]) else math.nan
        max_prior_14 = float(np.nanmax(prior_14)) if len(prior_14[np.isfinite(prior_14)]) else math.nan
        onset_pct = float(percentile[drought_idxs[0]])
        broad_flash = int(math.isfinite(max_prior_28) and max_prior_28 >= FLASH_PREVIOUS_PERCENTILE)
        strict_flash = int(
            math.isfinite(max_prior_21)
            and max_prior_21 >= STRICT_FLASH_PREVIOUS_PERCENTILE
            and onset_pct <= STRICT_FLASH_ONSET_PERCENTILE
        )
        severity = float(np.nansum(deficits))
        mean_deficit = float(np.nanmean(deficits))
        severity_norm = severity / q_mean_cms if math.isfinite(q_mean_cms) and q_mean_cms > 0 else math.nan
        mean_deficit_norm = mean_deficit / q_mean_cms if math.isfinite(q_mean_cms) and q_mean_cms > 0 else math.nan
        rows.append(
            {
                "event_id": eid,
                "gauge_id": gid,
                "start_date": dates.iloc[int(drought_idxs[0])],
                "end_date": dates.iloc[int(drought_idxs[-1])],
                "start_index": int(drought_idxs[0]),
                "end_index": int(drought_idxs[-1]),
                "duration_days": int(duration),
                "severity_deficit": round(severity, 6),
                "mean_flow_cms": "" if not math.isfinite(q_mean_cms) else round(q_mean_cms, 6),
                "severity_deficit_mean_flow_normalized": "" if not math.isfinite(severity_norm) else round(severity_norm, 6),
                "mean_deficit": round(mean_deficit, 6),
                "mean_deficit_mean_flow_normalized": "" if not math.isfinite(mean_deficit_norm) else round(mean_deficit_norm, 6),
                "min_percentile": round(float(np.nanmin(percentile[drought_idxs])), 6),
                "onset_percentile": round(onset_pct, 6),
                "max_previous_14d_percentile": "" if not math.isfinite(max_prior_14) else round(max_prior_14, 6),
                "max_previous_21d_percentile": "" if not math.isfinite(max_prior_21) else round(max_prior_21, 6),
                "max_previous_28d_percentile": "" if not math.isfinite(max_prior_28) else round(max_prior_28, 6),
                "flash_flag_broad_28d40": broad_flash,
                "flash_flag": strict_flash,
            }
        )
    return rows, event_id


def main(label: str = "q80", low_flow_nonexceedance: float = LOW_FLOW_NONEXCEEDANCE) -> int:
    out_events, out_state, out_thresh, qa_md = output_paths(label)
    raw = pd.read_csv(OBS_CSV)
    hydro = pd.read_csv(HYDRO_CSV)
    hydro["gauge_id"] = pd.to_numeric(hydro["gauge_id"], errors="coerce").astype("Int64").astype(str)
    q_mean_by_gid = dict(zip(hydro["gauge_id"], pd.to_numeric(hydro["q_mean"], errors="coerce")))
    date_dt = pd.to_datetime(raw[["year", "month", "day"]])
    dates = date_dt.dt.strftime("%Y-%m-%d")
    doy = date_dt.dt.dayofyear.to_numpy(dtype=int)
    gauge_ids = [c for c in raw.columns if c not in {"year", "month", "day"}]
    flow = raw[gauge_ids].apply(pd.to_numeric, errors="coerce")

    thresholds, percentiles = compute_thresholds(flow, doy, gauge_ids, low_flow_nonexceedance)
    threshold_out = pd.concat(
        [pd.DataFrame({"date": dates, "year": raw["year"], "month": raw["month"], "day": raw["day"]}), thresholds],
        axis=1,
    )
    threshold_out.to_csv(out_thresh, index=False, na_rep="", float_format="%.6f")

    all_rows = []
    state = pd.DataFrame({"date": dates, "year": raw["year"], "month": raw["month"], "day": raw["day"]})
    for gid in gauge_ids:
        rows, ids = event_rows_for_gauge(
            gid,
            dates,
            flow[gid].to_numpy(dtype=float),
            thresholds[gid].to_numpy(dtype=float),
            percentiles[gid].to_numpy(dtype=float),
            float(q_mean_by_gid.get(str(int(gid)), math.nan)),
            label,
        )
        all_rows.extend(rows)
        state[gid] = ids

    with out_events.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    state.to_csv(out_state, index=False)

    events_by_gauge = pd.Series([r["gauge_id"] for r in all_rows]).value_counts()
    broad_flash_count = sum(int(r["flash_flag_broad_28d40"]) for r in all_rows)
    strict_flash_count = sum(int(r["flash_flag"]) for r in all_rows)
    durations = np.array([int(r["duration_days"]) for r in all_rows], dtype=float)
    severity = np.array([float(r["severity_deficit"]) for r in all_rows], dtype=float)

    qa_md.write_text(
        "\n".join(
            [
                f"# CAMELS-IND Threshold Events {label.upper()} QA Note",
                "",
                "Date built: 2026-06-03",
                "",
                f"Task: Build daily threshold-level drought events for `{label}` with pooling, minimum duration, severity, and flash flags.",
                "",
                "## Method",
                "",
                f"Low-flow threshold `{label}` is implemented as the {low_flow_nonexceedance * 100:.1f}th non-exceedance percentile of observed daily streamflow. Thresholds are estimated by gauge and day of year using a circular 31-day smoothing window across 1980-2020. Drought runs are daily observed flow below threshold, pooled when separated by at most 5 observed non-drought days, and retained when the pooled event has at least 15 drought days.",
                "",
                "Severity is the sum of positive threshold deficits over drought days. I also store severity normalized by each gauge's mean observed flow to avoid interpreting downstream scale as drought amplification. The broad legacy flash flag is retained as `flash_flag_broad_28d40`, but the primary `flash_flag` is stricter: event onset percentile <= 10 and maximum day-of-year-adjusted flow percentile in the previous 21 observed days >= 60.",
                "",
                "## Outputs",
                "",
                f"- `data/processed/camels_ind_daily_thresholds_{label}.csv`",
                f"- `data/processed/camels_ind_threshold_events_{label}.csv`",
                f"- `data/processed/camels_ind_threshold_event_state_{label}.csv`",
                "",
                "## Counts",
                "",
                f"- Gauges processed: {len(gauge_ids)}",
                f"- Events retained: {len(all_rows)}",
                f"- Gauges with at least one event: {len(events_by_gauge)}",
                f"- Broad legacy flash-flagged events, 28d >=40: {broad_flash_count}",
                f"- Primary strict flash-flagged events, 21d >=60 and onset <=10: {strict_flash_count}",
                f"- Median events per active gauge: {float(events_by_gauge.median()):.1f}",
                f"- Median event duration: {float(np.median(durations)):.1f} days",
                f"- Median event severity: {float(np.median(severity)):.3f}",
                "",
                "## Caution",
                "",
                "The strict flash flag is a sensitivity correction after the broad 28-day >=40 screen classified most events as flash. For the main manuscript, Q80 remains primary; Q70/Q90 outputs are sensitivity products.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(
        f"label={label} events={len(all_rows)} gauges={len(events_by_gauge)} "
        f"strict_flash={strict_flash_count} broad_flash={broad_flash_count} "
        f"median_duration={np.median(durations):.1f}"
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="q80", help="Output threshold label, for example q70, q80, or q90.")
    parser.add_argument(
        "--nonexceedance",
        type=float,
        default=LOW_FLOW_NONEXCEEDANCE,
        help="Low-flow non-exceedance percentile as a fraction, e.g. 0.20 for Q80 exceedance.",
    )
    args = parser.parse_args()
    raise SystemExit(main(label=args.label, low_flow_nonexceedance=args.nonexceedance))
