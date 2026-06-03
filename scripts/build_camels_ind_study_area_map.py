#!/usr/bin/env python3
"""Build a self-contained CAMELS-IND study-area and nested-network map."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/camels_ind_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/camels_ind_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shapefile


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
CATCHMENTS_SHP = (
    ROOT
    / "data"
    / "raw"
    / "camels_ind"
    / "CAMELS_IND_Catchments_Streamflow_Sufficient"
    / "shapefiles_catchment"
    / "catchments.shp"
)
INVENTORY_CSV = ROOT / "data" / "processed" / "camels_ind_domain_inventory.csv"
EDGES_CSV = ROOT / "data" / "processed" / "camels_ind_direct_nested_edges.csv"
EVENTS_CSV = ROOT / "data" / "processed" / "camels_ind_threshold_events_q80.csv"
OUT_PNG = FIG_DIR / "figure_camels_ind_study_area_network.png"
OUT_SVG = FIG_DIR / "figure_camels_ind_study_area_network.svg"


def plot_shape(ax: plt.Axes, shp: shapefile.Shape, **kwargs: object) -> None:
    points = shp.points
    parts = list(shp.parts) + [len(points)]
    for start, end in zip(parts[:-1], parts[1:]):
        segment = points[start:end]
        if len(segment) < 2:
            continue
        xs = [p[0] for p in segment]
        ys = [p[1] for p in segment]
        ax.plot(xs, ys, **kwargs)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(INVENTORY_CSV, dtype={"gauge_id": str})
    edges = pd.read_csv(EDGES_CSV, dtype={"upstream_gauge_id": str, "downstream_gauge_id": str})
    events = pd.read_csv(EVENTS_CSV, dtype={"gauge_id": str})

    active_ids = set(events["gauge_id"].astype(str).unique())
    active = inventory[inventory["gauge_id"].astype(str).isin(active_ids)].copy()
    active["lon"] = pd.to_numeric(active["cwc_lon"], errors="coerce").fillna(
        pd.to_numeric(active["ghi_lon"], errors="coerce")
    )
    active["lat"] = pd.to_numeric(active["cwc_lat"], errors="coerce").fillna(
        pd.to_numeric(active["ghi_lat"], errors="coerce")
    )
    active = active.dropna(subset=["lon", "lat"])
    coords = active.set_index("gauge_id")[["lon", "lat"]].to_dict("index")

    fig, ax = plt.subplots(figsize=(7.2, 7.8), constrained_layout=True)

    reader = shapefile.Reader(str(CATCHMENTS_SHP))
    for shp in reader.shapes():
        plot_shape(ax, shp, color="#c8c8c8", linewidth=0.28, alpha=0.68, zorder=1)

    for row in edges.itertuples(index=False):
        u = str(row.upstream_gauge_id)
        v = str(row.downstream_gauge_id)
        if u not in coords or v not in coords:
            continue
        x = [coords[u]["lon"], coords[v]["lon"]]
        y = [coords[u]["lat"], coords[v]["lat"]]
        ax.plot(x, y, color="#476f8f", linewidth=0.55, alpha=0.42, zorder=2)

    ax.scatter(
        active["lon"],
        active["lat"],
        s=11,
        color="#ba4d3b",
        edgecolor="white",
        linewidth=0.25,
        alpha=0.9,
        zorder=3,
    )

    lon_min, lon_max = active["lon"].min(), active["lon"].max()
    lat_min, lat_max = active["lat"].min(), active["lat"].max()
    ax.set_xlim(lon_min - 1.0, lon_max + 1.0)
    ax.set_ylim(lat_min - 1.0, lat_max + 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("CAMELS-IND Q80 event gauges and direct nested edges", fontsize=12, fontweight="bold")
    ax.text(
        0.02,
        0.02,
        f"{len(active_ids)} event gauges; {len(edges)} direct nested edges",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#bfbfbf", "alpha": 0.92},
    )
    ax.grid(color="#eeeeee", linewidth=0.5)

    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_SVG)
    print(f"wrote {OUT_PNG} and {OUT_SVG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
