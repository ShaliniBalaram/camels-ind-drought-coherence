#!/usr/bin/env python3
"""Compute CAMELS-IND daily 30-day and 90-day Gringorten SSI drought states."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
CAMELS = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient"
OBS_CSV = CAMELS / "streamflow_timeseries" / "streamflow_observed.csv"
LSTM_CSV = CAMELS / "streamflow_timeseries" / "lstm_pred_streamflow.csv"
PROCESSED = ROOT / "data" / "processed"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_daily_drought_states_qa.md"

SCALES = [30, 90]
SOURCES = {
    "observed": OBS_CSV,
    "lstm": LSTM_CSV,
}
MIN_GROUP_VALUES = 10


def gringorten_1d(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    mask = np.isfinite(values)
    n = int(mask.sum())
    if n < MIN_GROUP_VALUES:
        return out
    ranks = stats.rankdata(values[mask], method="average")
    probs = (ranks - 0.44) / (n + 0.12)
    out[mask] = stats.norm.ppf(probs)
    return out


def compute_ssi(accum: pd.DataFrame, month_day: np.ndarray, gauge_ids: list[str]) -> pd.DataFrame:
    ssi = pd.DataFrame(np.nan, index=accum.index, columns=gauge_ids, dtype=float)
    for md in sorted(set(month_day)):
        idx = np.flatnonzero(month_day == md)
        values = accum.iloc[idx].to_numpy(dtype=float)
        z = np.apply_along_axis(gringorten_1d, 0, values)
        ssi.iloc[idx, :] = z
    return ssi


def write_wide(path: Path, dates: pd.DataFrame, values: pd.DataFrame, integer: bool = False) -> None:
    out = pd.concat([dates, values], axis=1)
    if integer:
        out.to_csv(path, index=False, na_rep="")
    else:
        out.to_csv(path, index=False, na_rep="", float_format="%.6f")


def process_source(source_name: str, path: Path) -> list[dict[str, object]]:
    raw = pd.read_csv(path)
    dates = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[["year", "month", "day"]]).dt.strftime("%Y-%m-%d"),
            "year": raw["year"],
            "month": raw["month"],
            "day": raw["day"],
        }
    )
    month_day = pd.to_datetime(raw[["year", "month", "day"]]).dt.strftime("%m-%d").to_numpy()
    gauge_ids = [c for c in raw.columns if c not in {"year", "month", "day"}]
    flow = raw[gauge_ids].apply(pd.to_numeric, errors="coerce")

    summary = []
    for scale in SCALES:
        accum = flow.rolling(scale, min_periods=scale).sum()
        ssi = compute_ssi(accum, month_day, gauge_ids)
        drought = (ssi < -1.0).astype("float")
        drought[ssi.isna()] = np.nan

        ssi_path = PROCESSED / f"camels_ind_daily_ssi_{source_name}_{scale}d.csv"
        drought_path = PROCESSED / f"camels_ind_daily_drought_{source_name}_{scale}d.csv"
        write_wide(ssi_path, dates, ssi)
        write_wide(drought_path, dates, drought.astype("Int64"), integer=True)

        valid_ssi = int(np.isfinite(ssi.to_numpy(dtype=float)).sum())
        drought_days = int(np.nansum(drought.to_numpy(dtype=float)))
        gauges_with_ssi = int((ssi.notna().sum(axis=0) > 0).sum())
        summary.append(
            {
                "source": source_name,
                "scale_days": scale,
                "ssi_path": ssi_path,
                "drought_path": drought_path,
                "valid_ssi": valid_ssi,
                "drought_days": drought_days,
                "gauges_with_ssi": gauges_with_ssi,
            }
        )
    return summary


def main() -> int:
    summaries = []
    for source_name, path in SOURCES.items():
        summaries.extend(process_source(source_name, path))

    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Daily Drought States QA Note",
                "",
                "Date built: 2026-06-02",
                "",
                "Task: C8.5 Compute daily observed-flow drought states and first gap-filled sensitivity states using CAMELS-IND observed and LSTM-predicted streamflow.",
                "",
                "## Method",
                "",
                "I computed rolling 30-day and 90-day streamflow sums for each CAMELS-IND gauge. Observed accumulations require complete observed data inside the rolling window. SSI is computed by gauge and calendar month-day using Gringorten plotting positions across years when at least 10 values are available. Drought states are `SSI < -1`.",
                "",
                "LSTM-predicted streamflow is processed with the same method as a gap-filled sensitivity product only. It is not treated as naturalised streamflow.",
                "",
                "## Outputs",
                "",
            ]
            + [
                f"- `{row['source']}` {row['scale_days']}d: `{Path(row['ssi_path']).relative_to(ROOT)}` and `{Path(row['drought_path']).relative_to(ROOT)}`; valid SSI values {row['valid_ssi']}; drought days {row['drought_days']}; gauges with SSI {row['gauges_with_ssi']}."
                for row in summaries
            ]
            + [
                "",
                "## Caution",
                "",
                "These are daily drought-state products. Propagation claims require C8.6 onset-lag analysis across the accepted nested catchment pairs.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    for row in summaries:
        print(
            f"{row['source']} {row['scale_days']}d valid_ssi={row['valid_ssi']} "
            f"drought_days={row['drought_days']} gauges={row['gauges_with_ssi']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
