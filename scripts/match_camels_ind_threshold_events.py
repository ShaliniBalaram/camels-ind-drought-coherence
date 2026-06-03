#!/usr/bin/env python3
"""Match CAMELS-IND upstream/downstream threshold drought events."""

from __future__ import annotations

import csv
import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EDGES_CSV = ROOT / "data" / "processed" / "camels_ind_direct_nested_edges.csv"

MAX_LAG_DAYS = 60


def input_events_path(event_label: str) -> Path:
    return ROOT / "data" / "processed" / f"camels_ind_threshold_events_{event_label}.csv"


def output_paths(output_label: str) -> tuple[Path, Path, Path]:
    return (
        ROOT / "data" / "processed" / f"camels_ind_event_matches_{output_label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_event_edge_metrics_{output_label}.csv",
        ROOT / "data" / "manifests" / f"camels_ind_event_matching_{output_label}_qa.md",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def overlap_days(a: dict[str, object], b: dict[str, object]) -> int:
    start = max(int(a["start_index"]), int(b["start_index"]))
    end = min(int(a["end_index"]), int(b["end_index"]))
    return max(0, end - start + 1)


def choose_match(
    up: dict[str, object],
    downstream_events: list[dict[str, object]],
    max_lag_days: int,
) -> tuple[dict[str, object] | None, str, int]:
    if not downstream_events:
        return None, "unmatched", 0
    overlaps = [(overlap_days(up, down), down) for down in downstream_events]
    max_overlap, best_overlap = max(overlaps, key=lambda x: x[0])
    if max_overlap > 0:
        return best_overlap, "overlap", max_overlap
    candidates = []
    up_start = int(up["start_index"])
    for down in downstream_events:
        lag = int(down["start_index"]) - up_start
        if 0 <= lag <= max_lag_days:
            candidates.append((lag, down))
    if candidates:
        lag, down = min(candidates, key=lambda x: x[0])
        return down, "nearest_onset", 0
    return None, "unmatched", 0


def safe_ratio(num: float, den: float) -> float:
    if den == 0 or not math.isfinite(num) or not math.isfinite(den):
        return math.nan
    return num / den


def median(values: list[float]) -> float:
    clean = [v for v in values if math.isfinite(v)]
    return float(np.median(clean)) if clean else math.nan


def main(event_label: str = "q80", output_label: str | None = None, max_lag_days: int = MAX_LAG_DAYS) -> int:
    if output_label is None:
        output_label = event_label if max_lag_days == MAX_LAG_DAYS else f"{event_label}_lag{max_lag_days}"
    events_csv = input_events_path(event_label)
    matches_csv, edge_csv, qa_md = output_paths(output_label)
    edges = read_csv(EDGES_CSV)
    events = read_csv(events_csv)
    by_gauge = defaultdict(list)
    for row in events:
        row["start_index"] = int(row["start_index"])
        row["end_index"] = int(row["end_index"])
        row["duration_days"] = int(row["duration_days"])
        row["severity_deficit"] = float(row["severity_deficit"])
        row["severity_deficit_mean_flow_normalized"] = (
            float(row["severity_deficit_mean_flow_normalized"])
            if row.get("severity_deficit_mean_flow_normalized", "") != ""
            else math.nan
        )
        row["mean_deficit_mean_flow_normalized"] = (
            float(row["mean_deficit_mean_flow_normalized"])
            if row.get("mean_deficit_mean_flow_normalized", "") != ""
            else math.nan
        )
        row["flash_flag"] = int(row["flash_flag"])
        by_gauge[row["gauge_id"]].append(row)
    for gid in by_gauge:
        by_gauge[gid].sort(key=lambda r: r["start_index"])

    match_rows = []
    edge_rows = []
    for edge in edges:
        u = edge["upstream_gauge_id"]
        v = edge["downstream_gauge_id"]
        up_events = by_gauge.get(u, [])
        down_events = by_gauge.get(v, [])
        edge_lags = []
        edge_severity_ratios = []
        edge_severity_ratios_norm = []
        edge_mean_deficit_ratios_norm = []
        edge_duration_ratios = []
        matched = 0
        flash_up = 0
        flash_matched = 0
        slow_up = 0
        slow_matched = 0
        for up in up_events:
            down, method, overlap = choose_match(up, down_events, max_lag_days)
            is_flash = int(up["flash_flag"])
            flash_up += is_flash
            slow_up += 1 - is_flash
            if down is None:
                lag = math.nan
                severity_ratio = math.nan
                duration_ratio = math.nan
                down_id = ""
            else:
                matched += 1
                flash_matched += is_flash
                slow_matched += 1 - is_flash
                lag = int(down["start_index"]) - int(up["start_index"])
                severity_ratio = safe_ratio(float(down["severity_deficit"]), float(up["severity_deficit"]))
                severity_ratio_norm = safe_ratio(
                    float(down["severity_deficit_mean_flow_normalized"]),
                    float(up["severity_deficit_mean_flow_normalized"]),
                )
                mean_deficit_ratio_norm = safe_ratio(
                    float(down["mean_deficit_mean_flow_normalized"]),
                    float(up["mean_deficit_mean_flow_normalized"]),
                )
                duration_ratio = safe_ratio(float(down["duration_days"]), float(up["duration_days"]))
                down_id = down["event_id"]
                edge_lags.append(float(lag))
                edge_severity_ratios.append(severity_ratio)
                edge_severity_ratios_norm.append(severity_ratio_norm)
                edge_mean_deficit_ratios_norm.append(mean_deficit_ratio_norm)
                edge_duration_ratios.append(duration_ratio)
            if down is None:
                severity_ratio_norm = math.nan
                mean_deficit_ratio_norm = math.nan
            match_rows.append(
                {
                    "upstream_gauge_id": u,
                    "downstream_gauge_id": v,
                    "upstream_event_id": up["event_id"],
                    "downstream_event_id": down_id,
                    "match_method": method,
                    "overlap_days": overlap,
                    "onset_lag_days": "" if not math.isfinite(lag) else int(lag),
                    "severity_ratio_downstream_upstream": "" if not math.isfinite(severity_ratio) else round(severity_ratio, 6),
                    "severity_ratio_flow_normalized_downstream_upstream": "" if not math.isfinite(severity_ratio_norm) else round(severity_ratio_norm, 6),
                    "mean_deficit_ratio_flow_normalized_downstream_upstream": "" if not math.isfinite(mean_deficit_ratio_norm) else round(mean_deficit_ratio_norm, 6),
                    "duration_ratio_downstream_upstream": "" if not math.isfinite(duration_ratio) else round(duration_ratio, 6),
                    "upstream_flash_flag": is_flash,
                    "upstream_start_date": up["start_date"],
                    "upstream_end_date": up["end_date"],
                    "downstream_start_date": "" if down is None else down["start_date"],
                    "downstream_end_date": "" if down is None else down["end_date"],
                }
            )

        n_up = len(up_events)
        edge_rows.append(
            {
                "upstream_gauge_id": u,
                "downstream_gauge_id": v,
                "upstream_events": n_up,
                "matched_events": matched,
                "unmatched_events": n_up - matched,
                "matched_fraction": "" if n_up == 0 else round(matched / n_up, 6),
                "buffering_fraction_unmatched": "" if n_up == 0 else round((n_up - matched) / n_up, 6),
                "median_onset_lag_days": "" if not math.isfinite(median(edge_lags)) else round(median(edge_lags), 3),
                "median_severity_ratio": "" if not math.isfinite(median(edge_severity_ratios)) else round(median(edge_severity_ratios), 6),
                "median_severity_ratio_flow_normalized": "" if not math.isfinite(median(edge_severity_ratios_norm)) else round(median(edge_severity_ratios_norm), 6),
                "median_mean_deficit_ratio_flow_normalized": "" if not math.isfinite(median(edge_mean_deficit_ratios_norm)) else round(median(edge_mean_deficit_ratios_norm), 6),
                "median_duration_ratio": "" if not math.isfinite(median(edge_duration_ratios)) else round(median(edge_duration_ratios), 6),
                "flash_upstream_events": flash_up,
                "flash_matched_fraction": "" if flash_up == 0 else round(flash_matched / flash_up, 6),
                "slow_upstream_events": slow_up,
                "slow_matched_fraction": "" if slow_up == 0 else round(slow_matched / slow_up, 6),
                "area_ratio_downstream_to_upstream": edge["area_ratio_downstream_to_upstream"],
                "upstream_basin": edge["upstream_basin"],
                "downstream_basin": edge["downstream_basin"],
            }
        )

    with matches_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(match_rows[0].keys()))
        writer.writeheader()
        writer.writerows(match_rows)

    with edge_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(edge_rows[0].keys()))
        writer.writeheader()
        writer.writerows(edge_rows)

    matched_fracs = [float(r["matched_fraction"]) for r in edge_rows if r["matched_fraction"] != ""]
    lag_values = [float(r["median_onset_lag_days"]) for r in edge_rows if r["median_onset_lag_days"] != ""]
    severity_values = [float(r["median_severity_ratio"]) for r in edge_rows if r["median_severity_ratio"] != ""]
    severity_norm_values = [
        float(r["median_severity_ratio_flow_normalized"])
        for r in edge_rows
        if r["median_severity_ratio_flow_normalized"] != ""
    ]
    mean_deficit_norm_values = [
        float(r["median_mean_deficit_ratio_flow_normalized"])
        for r in edge_rows
        if r["median_mean_deficit_ratio_flow_normalized"] != ""
    ]
    buffering = [float(r["buffering_fraction_unmatched"]) for r in edge_rows if r["buffering_fraction_unmatched"] != ""]
    total_up = sum(int(r["upstream_events"]) for r in edge_rows)
    total_matched = sum(int(r["matched_events"]) for r in edge_rows)

    qa_md.write_text(
        "\n".join(
            [
                f"# CAMELS-IND Event Matching {output_label.upper()} QA Note",
                "",
                "Date built: 2026-06-03",
                "",
                f"Task: Match upstream and downstream drought events for event label `{event_label}` with output label `{output_label}`.",
                "",
                "## Method",
                "",
                f"For each direct nested edge and upstream `{event_label}` threshold event, I selected the downstream event with maximum temporal overlap. If no downstream event overlapped, I selected the nearest downstream onset within {max_lag_days} days after the upstream onset. Unmatched upstream events are retained as buffering/non-coherent event cases. Raw severity ratios are retained for traceability, but should not be interpreted as downstream amplification because deficit sums scale with discharge, event duration, catchment size, and repeated matching to long downstream events. Flow-normalized total-severity and mean-deficit ratios are provided as diagnostics.",
                "",
                "## Outputs",
                "",
                f"- `data/processed/camels_ind_event_matches_{output_label}.csv`",
                f"- `data/processed/camels_ind_event_edge_metrics_{output_label}.csv`",
                "",
                "## Counts",
                "",
                f"- Direct nested edges: {len(edge_rows)}",
                f"- Upstream event opportunities across edges: {total_up}",
                f"- Matched upstream events: {total_matched}",
                f"- Overall matched fraction: {total_matched / total_up:.3f}",
                f"- Median edge matched fraction: {float(np.median(matched_fracs)):.3f}",
                f"- Median edge buffering fraction: {float(np.median(buffering)):.3f}",
                f"- Median edge onset lag: {float(np.median(lag_values)):.1f} days",
                f"- Median edge raw severity ratio: {float(np.median(severity_values)):.3f}",
                f"- Median edge flow-normalized severity ratio: {float(np.median(severity_norm_values)):.3f}",
                f"- Median edge flow-normalized mean-deficit ratio: {float(np.median(mean_deficit_norm_values)):.3f}",
                "",
                "## Caution",
                "",
                "Q80 with a 60-day matching window remains the primary manuscript product. Other output labels are sensitivity products.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(
        f"output_label={output_label} event_label={event_label} max_lag={max_lag_days} "
        f"edges={len(edge_rows)} upstream_events={total_up} matched={total_matched} "
        f"median_lag={np.median(lag_values):.1f}"
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-label", default="q80", help="Input event label, for example q70, q80, or q90.")
    parser.add_argument("--output-label", default=None, help="Output label for match and edge-metric files.")
    parser.add_argument("--max-lag-days", type=int, default=MAX_LAG_DAYS, help="Nearest-onset matching window in days.")
    args = parser.parse_args()
    raise SystemExit(main(event_label=args.event_label, output_label=args.output_label, max_lag_days=args.max_lag_days))
