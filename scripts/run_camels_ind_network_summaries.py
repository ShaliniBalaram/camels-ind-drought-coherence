#!/usr/bin/env python3
"""Build CAMELS-IND active network, early/late, and sliding-window summaries."""

from __future__ import annotations

import csv
import math
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
EDGES_CSV = ROOT / "data" / "processed" / "camels_ind_direct_nested_edges.csv"
PROCESSED = ROOT / "data" / "processed"
FULL_METRICS = PROCESSED / "camels_ind_onset_lag_metrics.csv"
SENS_CSV = PROCESSED / "camels_ind_active_network_threshold_sensitivity.csv"
PERIOD_CSV = PROCESSED / "camels_ind_early_late_onset_metrics.csv"
WINDOW_CSV = PROCESSED / "camels_ind_sliding_window_network_metrics.csv"
TREND_CSV = PROCESSED / "camels_ind_sliding_window_trends.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_network_summaries_qa.md"

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
PRIMARY_THRESHOLD = 0.3
SCALES = [30, 90]
LAG_MIN = 1
LAG_MAX = 30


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


def edge_probability(up_state: np.ndarray, down_state: np.ndarray, mask: np.ndarray) -> tuple[int, int, float, float]:
    up_state = up_state.copy()
    down_state = down_state.copy()
    up_state[~mask] = np.nan
    down_state[~mask] = np.nan
    up_onset = onset(up_state)
    down_onset = onset(down_state)
    down_onset_idx = np.flatnonzero(down_onset)
    upstream_idx = [idx for idx in np.flatnonzero(up_onset) if np.isfinite(down_state[idx])]
    lags = []
    for idx in upstream_idx:
        lag = first_lag_after(idx, down_onset_idx)
        if lag is not None:
            lags.append(lag)
    n = len(upstream_idx)
    p = len(lags) / n if n else math.nan
    med_lag = float(np.median(lags)) if lags else math.nan
    return n, len(lags), p, med_lag


def graph_stats(node_ids: list[str], edges: list[tuple[str, str, float]]) -> dict[str, object]:
    adjacency = defaultdict(list)
    indegree = defaultdict(int)
    weights = []
    for u, v, w in edges:
        adjacency[u].append(v)
        indegree[v] += 1
        weights.append(w)
    q = deque([n for n in node_ids if indegree[n] == 0])
    seen = []
    while q:
        u = q.popleft()
        seen.append(u)
        for v in adjacency[u]:
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)
    return {
        "active_edges": len(edges),
        "active_edge_density": round(len(edges) / 185, 6),
        "median_active_probability": "" if not weights else round(float(np.median(weights)), 6),
        "active_sources": sum(1 for n in node_ids if not any(v == n for _, v, _ in edges) and adjacency[n]),
        "active_sinks": sum(1 for n in node_ids if not adjacency[n] and any(v == n for _, v, _ in edges)),
        "acyclic": int(len(seen) == len(node_ids)),
    }


def threshold_sensitivity(full_rows: list[dict[str, str]], node_ids: list[str]) -> list[dict[str, object]]:
    out = []
    for scale in SCALES:
        subset = [r for r in full_rows if r["source"] == "observed" and int(r["scale_days"]) == scale and r["conditional_probability_1_30d"] != ""]
        for threshold in THRESHOLDS:
            active = [
                (r["upstream_gauge_id"], r["downstream_gauge_id"], float(r["conditional_probability_1_30d"]))
                for r in subset
                if float(r["conditional_probability_1_30d"]) >= threshold
            ]
            out.append({"scale_days": scale, "threshold": threshold, **graph_stats(node_ids, active)})
    return out


def load_drought(scale: int) -> pd.DataFrame:
    path = PROCESSED / f"camels_ind_daily_drought_observed_{scale}d.csv"
    df = pd.read_csv(path)
    gauge_cols = [c for c in df.columns if c not in {"date", "year", "month", "day"}]
    df[gauge_cols] = df[gauge_cols].apply(pd.to_numeric, errors="coerce")
    return df


def compute_period_rows(edges: list[dict[str, str]], period_name: str, mask: np.ndarray, drought_by_scale: dict[int, pd.DataFrame]) -> list[dict[str, object]]:
    rows = []
    for scale in SCALES:
        drought = drought_by_scale[scale]
        for edge in edges:
            n, successes, p, med_lag = edge_probability(
                drought[edge["upstream_gauge_id"]].to_numpy(dtype=float),
                drought[edge["downstream_gauge_id"]].to_numpy(dtype=float),
                mask,
            )
            rows.append(
                {
                    "period": period_name,
                    "scale_days": scale,
                    "upstream_gauge_id": edge["upstream_gauge_id"],
                    "downstream_gauge_id": edge["downstream_gauge_id"],
                    "upstream_onsets": n,
                    "successes_1_30d": successes,
                    "conditional_probability_1_30d": "" if math.isnan(p) else round(p, 6),
                    "median_lag_days": "" if math.isnan(med_lag) else round(med_lag, 3),
                }
            )
    return rows


def sliding_windows(edges: list[dict[str, str]], drought_by_scale: dict[int, pd.DataFrame], node_ids: list[str]) -> list[dict[str, object]]:
    years = drought_by_scale[30]["year"].to_numpy(dtype=int)
    out = []
    for start in range(1980, 2012):
        end = start + 9
        mask = (years >= start) & (years <= end)
        for scale in SCALES:
            drought = drought_by_scale[scale]
            weighted_edges = []
            probs = []
            for edge in edges:
                n, successes, p, med_lag = edge_probability(
                    drought[edge["upstream_gauge_id"]].to_numpy(dtype=float),
                    drought[edge["downstream_gauge_id"]].to_numpy(dtype=float),
                    mask,
                )
                if not math.isnan(p):
                    probs.append(p)
                    if p >= PRIMARY_THRESHOLD:
                        weighted_edges.append((edge["upstream_gauge_id"], edge["downstream_gauge_id"], p))
            stats_row = graph_stats(node_ids, weighted_edges)
            out.append(
                {
                    "scale_days": scale,
                    "window_start": start,
                    "window_end": end,
                    "edges_with_probability": len(probs),
                    "median_edge_probability": "" if not probs else round(float(np.median(probs)), 6),
                    **stats_row,
                }
            )
    return out


def trend_rows(window_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    out = []
    for scale in SCALES:
        subset = [r for r in window_rows if int(r["scale_days"]) == scale]
        x = np.array([int(r["window_start"]) for r in subset], dtype=float)
        for metric in ["median_edge_probability", "active_edge_density", "active_edges"]:
            y = np.array([float(r[metric]) for r in subset if r[metric] != ""], dtype=float)
            xx = np.array([int(r["window_start"]) for r in subset if r[metric] != ""], dtype=float)
            tau, p = stats.kendalltau(xx, y)
            slope = stats.theilslopes(y, xx).slope if len(y) >= 2 else math.nan
            out.append(
                {
                    "scale_days": scale,
                    "metric": metric,
                    "kendall_tau": "" if math.isnan(tau) else round(float(tau), 6),
                    "p_value": "" if math.isnan(p) else round(float(p), 6),
                    "theil_sen_slope_per_year": "" if math.isnan(slope) else round(float(slope), 6),
                    "n_windows": len(y),
                }
            )
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    edges = read_edges()
    node_ids = sorted({r["upstream_gauge_id"] for r in edges} | {r["downstream_gauge_id"] for r in edges}, key=int)
    with FULL_METRICS.open("r", newline="", encoding="utf-8") as handle:
        full_rows = list(csv.DictReader(handle))

    sensitivity = threshold_sensitivity(full_rows, node_ids)
    write_csv(SENS_CSV, sensitivity)

    drought_by_scale = {scale: load_drought(scale) for scale in SCALES}
    years = drought_by_scale[30]["year"].to_numpy(dtype=int)
    period_rows = []
    period_rows.extend(compute_period_rows(edges, "early_1980_2000", (years >= 1980) & (years <= 2000), drought_by_scale))
    period_rows.extend(compute_period_rows(edges, "late_2001_2020", (years >= 2001) & (years <= 2020), drought_by_scale))
    write_csv(PERIOD_CSV, period_rows)

    window_rows = sliding_windows(edges, drought_by_scale, node_ids)
    write_csv(WINDOW_CSV, window_rows)
    trends = trend_rows(window_rows)
    write_csv(TREND_CSV, trends)

    primary = [r for r in sensitivity if float(r["threshold"]) == PRIMARY_THRESHOLD]
    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Network Summaries QA Note",
                "",
                "Date built: 2026-06-02",
                "",
                "Task: C8.9 Rebuild active-network metrics, early/late contrasts, sliding-window trends, and sensitivity checks for the CAMELS-IND network.",
                "",
                "## Outputs",
                "",
                "- `data/processed/camels_ind_active_network_threshold_sensitivity.csv`",
                "- `data/processed/camels_ind_early_late_onset_metrics.csv`",
                "- `data/processed/camels_ind_sliding_window_network_metrics.csv`",
                "- `data/processed/camels_ind_sliding_window_trends.csv`",
                "",
                "## Primary Threshold Summary",
                "",
            ]
            + [
                f"- {row['scale_days']}d threshold {row['threshold']}: active edges {row['active_edges']}; density {row['active_edge_density']}; median active probability {row['median_active_probability']}."
                for row in primary
            ]
            + [
                "",
                "## Sliding-Window Trend Screening",
                "",
            ]
            + [
                f"- {row['scale_days']}d `{row['metric']}`: tau {row['kendall_tau']}; slope/year {row['theil_sen_slope_per_year']}; p {row['p_value']}."
                for row in trends
            ]
            + [
                "",
                "## Caution",
                "",
                "The early/late and sliding-window summaries are first screening products. Overlapping 10-year windows make trend p-values diagnostic rather than independent-sample inference.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"sensitivity={len(sensitivity)} period_rows={len(period_rows)} windows={len(window_rows)} trends={len(trends)}")
    for row in primary:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
