#!/usr/bin/env python3
"""Build first CAMELS-IND inventory and overlap table for the pivot."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path

from osgeo import ogr, osr


ROOT = Path(__file__).resolve().parents[1]
SUPPORT = ROOT / "archive" / "non_camels_main_cleanup_2026-06-03"
CAMELS = ROOT / "data" / "raw" / "camels_ind" / "CAMELS_IND_Catchments_Streamflow_Sufficient"
OBS_CSV = CAMELS / "streamflow_timeseries" / "streamflow_observed.csv"
NAME_CSV = CAMELS / "attributes_csv" / "camels_ind_name.csv"
TOPO_CSV = CAMELS / "attributes_csv" / "camels_ind_topo.csv"
ANTH_CSV = CAMELS / "attributes_csv" / "camels_ind_anth.csv"
CATCH_SHP = CAMELS / "shapefiles_catchment" / "catchments.shp"
GAUGE_SHP = CAMELS / "shapefiles_catchment" / "gauge_stations.shp"
DOMAIN_GPKG = SUPPORT / "data" / "processed" / "domain_pfaf_453_454.gpkg"
STREAMS_GPKG = SUPPORT / "data" / "processed" / "streams_pfaf_453_454.gpkg"
GHSA_INV = SUPPORT / "data" / "processed" / "ghsa_wris_gauge_inventory_pfaf_453_454.csv"
OUT_CSV = ROOT / "data" / "processed" / "camels_ind_domain_inventory.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_domain_inventory_qa.md"

TOTAL_DAYS = 14976


def norm_gid(value) -> str:
    return str(int(str(value)))


def read_table(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {row["gauge_id"]: row for row in reader}


def blank_or_float(value: str) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def observed_availability() -> dict[str, dict[str, object]]:
    out = defaultdict(lambda: {"days": 0, "first": "", "last": "", "positive": 0, "zero": 0})
    with OBS_CSV.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        gauge_ids = [c for c in reader.fieldnames or [] if c not in {"year", "month", "day"}]
        for row in reader:
            iso = date(int(row["year"]), int(row["month"]), int(row["day"])).isoformat()
            for gid in gauge_ids:
                value = blank_or_float(row[gid])
                if value is None:
                    continue
                rec = out[gid]
                rec["days"] += 1
                rec["first"] = rec["first"] or iso
                rec["last"] = iso
                if value == 0:
                    rec["zero"] += 1
                elif value > 0:
                    rec["positive"] += 1
    return out


def layer(path: Path, name: str | None = None):
    ds = ogr.Open(str(path))
    if ds is None:
        raise SystemExit(f"Could not open {path}")
    lyr = ds.GetLayerByName(name) if name else ds.GetLayer(0)
    if lyr is None:
        raise SystemExit(f"Could not open layer {name or 0} in {path}")
    return ds, lyr


def union_domain() -> ogr.Geometry:
    ds, lyr = layer(DOMAIN_GPKG, "domain_pfaf_453_454")
    union = None
    for feat in lyr:
        geom = feat.GetGeometryRef().Clone()
        union = geom if union is None else union.Union(geom)
    if union is None:
        raise SystemExit("Domain geometry was empty")
    return union


def spatial_flags(domain: ogr.Geometry) -> tuple[dict[str, int], dict[str, int]]:
    catch_flags = {}
    ds, lyr = layer(CATCH_SHP)
    for feat in lyr:
        gid = norm_gid(feat.GetField("gauge_id"))
        catch_flags[gid] = int(feat.GetGeometryRef().Intersects(domain))
    gauge_flags = {}
    ds, lyr = layer(GAUGE_SHP)
    for feat in lyr:
        gid = norm_gid(feat.GetField("gauge_id"))
        gauge_flags[gid] = int(feat.GetGeometryRef().Intersects(domain))
    return catch_flags, gauge_flags


def transformed_stream_geometries():
    source = osr.SpatialReference()
    source.ImportFromEPSG(4326)
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target = osr.SpatialReference()
    target.ImportFromEPSG(7755)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(source, target)

    geoms = []
    ds, lyr = layer(STREAMS_GPKG)
    for feat in lyr:
        geom = feat.GetGeometryRef().Clone()
        geom.Transform(transform)
        seg_id = int(feat.GetField("seg_id"))
        pfaf_l3 = int(feat.GetField("pfaf_l3"))
        geoms.append((seg_id, pfaf_l3, geom))
    return geoms, transform


def nearest_streams() -> dict[str, tuple[int, int, float]]:
    stream_geoms, transform = transformed_stream_geometries()
    out = {}
    ds, lyr = layer(GAUGE_SHP)
    for feat in lyr:
        gid = norm_gid(feat.GetField("gauge_id"))
        geom = feat.GetGeometryRef().Clone()
        geom.Transform(transform)
        best = (None, None, math.inf)
        for seg_id, pfaf_l3, stream in stream_geoms:
            dist = geom.Distance(stream)
            if dist < best[2]:
                best = (seg_id, pfaf_l3, dist)
        out[gid] = best
    return out


def ghsa_overlap() -> dict[str, dict[str, str]]:
    out = {}
    if not GHSA_INV.exists():
        return out
    with GHSA_INV.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            out[row["ghsa_stn"]] = row
    return out


def main() -> int:
    names = read_table(NAME_CSV)
    topo = read_table(TOPO_CSV)
    anth = read_table(ANTH_CSV)
    availability = observed_availability()
    domain = union_domain()
    catch_flags, gauge_flags = spatial_flags(domain)
    nearest = nearest_streams()
    ghsa = ghsa_overlap()

    rows = []
    for gid in sorted(names, key=lambda x: int(x)):
        name = names[gid]
        top = topo.get(gid, {})
        ant = anth.get(gid, {})
        avail = availability.get(gid, {})
        ghsa_key = f"IN-{name.get('ghi_stn_id', '')}"
        ghsa_row = ghsa.get(ghsa_key)
        seg_id, pfaf_l3, distance_m = nearest.get(gid, ("", "", math.nan))
        observed_days = int(avail.get("days", 0))
        rows.append(
            {
                "gauge_id": gid,
                "ghi_stn_id": name.get("ghi_stn_id", ""),
                "ghsa_stn": ghsa_key,
                "in_prior_ghsa_inventory": int(ghsa_row is not None),
                "cwc_site_name": name.get("cwc_site_name", ""),
                "river_basin": name.get("river_basin", ""),
                "cwc_river": name.get("cwc_river", ""),
                "flow_availability_source_percent": name.get("flow_availability", ""),
                "observed_days_1980_2020": observed_days,
                "observed_availability_fraction": round(observed_days / TOTAL_DAYS, 6),
                "observed_positive_days": int(avail.get("positive", 0)),
                "observed_zero_days": int(avail.get("zero", 0)),
                "first_observed_day": avail.get("first", ""),
                "last_observed_day": avail.get("last", ""),
                "catchment_intersects_pfaf_453_454": catch_flags.get(gid, 0),
                "gauge_in_pfaf_453_454": gauge_flags.get(gid, 0),
                "nearest_chuphal_seg_id": seg_id,
                "nearest_chuphal_pfaf_l3": pfaf_l3,
                "nearest_chuphal_distance_m": "" if math.isnan(distance_m) else round(distance_m, 3),
                "cwc_lat": top.get("cwc_lat", ""),
                "cwc_lon": top.get("cwc_lon", ""),
                "ghi_lat": top.get("ghi_lat", ""),
                "ghi_lon": top.get("ghi_lon", ""),
                "ghi_area": top.get("ghi_area", ""),
                "num_dams": ant.get("num_dams", ""),
                "n_dams": ant.get("n_dams", ""),
                "res_store_sum": ant.get("res_store_sum", ""),
                "total_storage": ant.get("total_storage", ""),
                "reservoir_index": ant.get("reservoir_index", ""),
                "pop_density_2020": ant.get("pop_density_2020", ""),
                "urban_frac_2005": ant.get("urban_frac_2005", ""),
                "crops_frac_2005": ant.get("crops_frac_2005", ""),
            }
        )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    domain_catch = sum(int(r["catchment_intersects_pfaf_453_454"]) for r in rows)
    domain_gauge = sum(int(r["gauge_in_pfaf_453_454"]) for r in rows)
    ghsa_matches = sum(int(r["in_prior_ghsa_inventory"]) for r in rows)
    both = sum(
        int(r["catchment_intersects_pfaf_453_454"]) and int(r["in_prior_ghsa_inventory"])
        for r in rows
    )
    high_avail = sum(float(r["observed_availability_fraction"]) >= 0.30 for r in rows)

    QA_MD.write_text(
        "\n".join(
            [
                "# CAMELS-IND Domain Inventory QA Note",
                "",
                "Date built: 2026-06-02",
                "",
                "Task: C8.3 Build the CAMELS-IND catchment/gauge inventory for the study domain and record overlap with current GHSA/WRIS and Chuphal-Mishra products.",
                "",
                "## What Was Built",
                "",
                "I built `data/processed/camels_ind_domain_inventory.csv` from CAMELS-IND name, topography, anthropogenic attributes, observed daily streamflow availability, gauge/catchment shapefiles, the previous PFAF 453/454 domain, the previous GHSA/WRIS gauge inventory, and nearest Chuphal-Mishra stream reaches.",
                "",
                "## Counts",
                "",
                f"- CAMELS-IND streamflow-sufficient catchments: {len(rows)}",
                f"- Catchment polygons intersecting PFAF 453/454: {domain_catch}",
                f"- Gauge points inside PFAF 453/454: {domain_gauge}",
                f"- CAMELS IDs matching previous GHSA inventory via `IN-{{ghi_stn_id}}`: {ghsa_matches}",
                f"- Catchments both intersecting PFAF 453/454 and matching previous GHSA inventory: {both}",
                f"- Catchments with observed daily availability >= 0.30 in the local table: {high_avail}",
                "",
                "## Method Notes",
                "",
                "The spatial domain flags use EPSG:4326 intersection against the archived HydroBASINS PFAF 453/454 domain. Nearest Chuphal-Mishra reach distances are computed in EPSG:7755 from CAMELS gauge points to the previous Chuphal-Mishra PFAF 453/454 stream subset.",
                "",
                "## Caution",
                "",
                "C8.3 is an inventory step, not a propagation result. The pivot still depends on C8.4: enough physically nested upstream-downstream catchment pairs.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(
        f"rows={len(rows)} domain_catch={domain_catch} domain_gauge={domain_gauge} "
        f"ghsa_matches={ghsa_matches} both={both} high_avail={high_avail}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
