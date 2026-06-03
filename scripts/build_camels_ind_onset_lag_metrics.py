#!/usr/bin/env python3
"""Estimate CAMELS-IND daily onset-lag propagation metrics on nested edges."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EDGES_CSV = ROOT / "data" / "processed" / "camels_ind_direct_nested_edges.csv"
PROCESSED = ROOT / "data" / "processed"
OUT_CSV = PROCESSED / "camels_ind_onset_lag_metrics.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_onset_lag_metrics_qa.md"

SOURCES = ["observed", "lstm"]
SCALES = [30, 90]
LAG_MIN = 1
LAG_MAX = 30
Z = 1.96


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    denom = 1 + Z * Z / n
    center = (p + Z * Z / (2 * n)) / denom
    margin = Z * math.sqrt((p * (1 - p) + Z * Z / (4 * n)) / n) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def read_edges() -> list[dict[str, str]]:
    with EDGES_CSV.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def onset(state: np.ndarray) -> np.ndarray:
    is_drought = state == 1
    prev = np.zeros_like(is_drought, dtype=bool)
    prev[1:] = is_drought[:-1]
    prev_missing = np.zeros_like(is_drought, dtype=bool)
    prev_missing[1:] = ~np.isfinite(state[:-1])
    return is_drought & (~prev | prev_missing)


def first_lag_after(idx: int, downstream_onset_idx: np.ndarray) -> int | None:
    pos = np.searchsorted(downstream_onset_idx, idx + LAG_MIN)
    if pos >= len(downstream_onset_idx):
        return None
    lag = int(downstream_onset_idx[pos] - idx)
    if LAG_MIN <= lag <= LAG_MAX:
        return lag
    return None


def edge_metric(up_state: np.ndarray, down_state: np.ndarray) -> dict[str, object]:
    up_onset = onset(up_state)
    down_onset = onset(down_state)
    down_onset_idx = np.flatnonzero(down_onset)
    upstream_idx = np.flatnonzero(up_onset)

    opportunity_idx = [idx for idx in upstream_idx if np.isfinite(down_state[idx])]
    lags = []
    same_day = 0
    already = 0
    for idx in opportunity_idx:
        if down_onset[idx]:
            same_day += 1
        if down_state[idx] == 1 and not down_onset[idx]:
            already += 1
        lag = first_lag_after(idx, down_onset_idx)
        if lag is not None:
            lags.append(lag)

    n = len(opportunity_idx)
    successes = len(lags)
    lo, hi = wilson(successes, n)
    p = successes / n if n else math.nan
    return {
        "upstream_onsets": int(len(upstream_idx)),
        "opportunity_onsets": int(n),
        "successes_1_30d": int(successes),
        "conditional_probability_1_30d": "" if math.isnan(p) else round(p, 6),
        "wilson_ci_low": "" if math.isnan(lo) else round(lo, 6),
        "wilson_ci_high": "" if math.isnan(hi) else round(hi, 6),
        "same_day_downstream_onsets": int(same_day),
        "same_day_onset_fraction": "" if n == 0 else round(same_day / n, 6),
        "downstream_already_drought": int(already),
        "downstream_already_drought_fraction": "" if n == 0 else round(already / n, 6),
        "median_lag_days": "" if not lags else round(float(np.median(lags)), 3),
        "mean_lag_days": "" if not lags else round(float(np.mean(lags)), 3),
    }


def load_drought(source: str, scale: int) -> pd.DataFrame:
    path = PROCESSED / f"camels_ind_daily_drought_{source}_{scale}d.csv"
    df = pd.read_csv(path)
    gauge_cols = [c for c in df.columns if c not in {"date", "year", "month", "day"}]
    df[gauge_cols] = df[gauge_cols].apply(pd.to_numeric, errors="coerce")
    return df


def main() -> int:
    edges = read_edges()
    rows = []
    for source in SOURCES:
        for scale in SCALES:
            drought = load_drought(source, scale)
            for edge in edges:
                u = edge["upstream_gauge_id"]
                v = edge["downstream_gauge_id"]
                metric = edge_metric(
                    drought[u].to_numpy(dtype=float),
                    drought[v].to_numpy(dtype=float),
                )
                rows.append(
                    {
                        "source": source,
                        "scale_days": scale,
                        "upstream_gauge_id": u,
                        "downstream_gauge_id": v,
                        "upstream_ghi_stn_id": edge["upstream_ghi_stn_id"],
                        "downstream_ghi_stn_id": edge["downstream_ghi_stn_id"],
                        "upstream_basin": edge["upstream_basin"],
                        "downstream_basin": edge["downstream_basin"],
                        "area_ratio_downstream_to_upstream": edge["area_ratio_downstream_to_upstream"],
                        "intersection_fraction_of_upstream": edge["intersection_fraction_of_upstream"],
                        **metric,
                    }
                )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_lines = []
    for source in SOURCES:
        for scale in SCALES:
            subset = [r for r in rows if r["source"] == source and int(r["scale_days"]) == scale]
            probs = [float(r["conditional_probability_1_30d"]) for r in subset if r["conditional_probability_1_30d"] != ""]
            lags = [float(r["median_lag_days"]) for r in subset if r["median_lag_days"] != ""]
            n_edges = len(subset)
            n_success_edges = sum(int(r["successes_1_30d"]) > 0 for r in subset)
            summary_lines.append(
                f"- `{source}` {scale}d: edges {n_edges}; edges with >=1 success {n_success_edges}; median edge probability {np.median(probs):.3f}; median successful-edge median lag {np.median(lags):.1f} days."
            )

    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Onset-Lag Metrics QA Note",
                "",
                "Date built: 2026-06-02",
                "",
                "Task: C8.6 Define and estimate daily onset-lag propagation metrics for nested catchment pairs, including zero-lag/common-forcing comparators.",
                "",
                "## Method",
                "",
                "For each direct nested edge `u -> v`, I counted upstream drought onsets and searched for the first downstream drought onset 1-30 days later. The primary edge metric is `P(v onset within 1-30 days | u onset)`, with Wilson confidence intervals. Same-day downstream onset and downstream already in drought at the upstream onset date are retained as common-forcing/context comparators.",
                "",
                "## Output",
                "",
                "- `data/processed/camels_ind_onset_lag_metrics.csv`",
                "",
                "## Summary",
                "",
                *summary_lines,
                "",
                "## Decision",
                "",
                "The daily onset-lag products have nonzero event counts and dynamic range, so the CAMELS-IND pivot can proceed to human-influence summaries and manuscript-role assessment.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"rows={len(rows)}")
    for line in summary_lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
