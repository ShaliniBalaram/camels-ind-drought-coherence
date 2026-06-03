#!/usr/bin/env python3
"""Condition CAMELS-IND event coherence on monsoon climate drivers."""

from __future__ import annotations

import hashlib
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
except Exception:  # pragma: no cover - only used if statsmodels changes.
    BinomialBayesMixedGLM = None


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "climate_indices"
ONI_RAW = RAW / "oni_cpc_oni_ascii.txt"
DMI_RAW = RAW / "dmi_psl_hadisst_long.data"

OUT_YEARS = ROOT / "data" / "processed" / "camels_ind_monsoon_climate_years.csv"

ONI_SOURCE = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
DMI_SOURCE = "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"

START_YEAR = 1980
END_YEAR = 2020
START_MONSOON_YEAR = START_YEAR - 1
ONI_EL_NINO_THRESHOLD = 0.5
MONSOON_MONTHS = {6, 7, 8, 9}


def input_matches_path(match_label: str) -> Path:
    return ROOT / "data" / "processed" / f"camels_ind_event_matches_{match_label}.csv"


def output_paths(output_label: str) -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    return (
        ROOT / "data" / "processed" / f"camels_ind_event_matches_climate_{output_label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_climate_conditioned_event_coherence_{output_label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_climate_year_level_matched_fraction_{output_label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_climate_year_level_tests_{output_label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_climate_leave_one_year_out_{output_label}.csv",
        ROOT / "data" / "processed" / f"camels_ind_climate_mixed_model_{output_label}.csv",
        ROOT / "data" / "manifests" / f"camels_ind_climate_conditioning_{output_label}_qa.md",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_oni() -> pd.DataFrame:
    oni = pd.read_csv(ONI_RAW, sep=r"\s+")
    oni = oni.rename(columns={"YR": "year", "ANOM": "oni_anomaly"})
    oni = oni[oni["SEAS"].isin(["JJA", "JAS"])].copy()
    grouped = oni.groupby("year", as_index=False).agg(
        oni_jja_jas_mean=("oni_anomaly", "mean"),
        oni_jja_jas_count=("oni_anomaly", "count"),
    )
    return grouped


def parse_dmi() -> pd.DataFrame:
    rows = []
    for line in DMI_RAW.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 13:
            continue
        try:
            year = int(parts[0])
            values = [float(v) for v in parts[1:13]]
        except ValueError:
            continue
        cleaned = [math.nan if v <= -999.0 else v for v in values]
        jjas = np.array(cleaned[5:9], dtype=float)
        rows.append(
            {
                "year": year,
                "dmi_jjas_mean": float(np.nanmean(jjas)) if np.isfinite(jjas).any() else math.nan,
                "dmi_jjas_count": int(np.isfinite(jjas).sum()),
            }
        )
    return pd.DataFrame(rows)


def classify_driver(row: pd.Series) -> str:
    el_nino = bool(row["el_nino_monsoon"])
    la_nina = bool(row["la_nina_monsoon"])
    dmi_class = row["dmi_tercile_class"]
    if el_nino and dmi_class == "high_dmi":
        return "el_nino_high_dmi_offset_sensitivity"
    if el_nino and dmi_class == "low_dmi":
        return "el_nino_low_dmi_compound_sensitivity"
    if el_nino:
        return "el_nino_mid_dmi"
    if la_nina and dmi_class == "low_dmi":
        return "la_nina_low_dmi"
    if la_nina:
        return "la_nina_mid_or_high_dmi"
    if dmi_class == "high_dmi":
        return "high_dmi_only"
    if dmi_class == "low_dmi":
        return "low_dmi_only"
    return "neutral_other"


def climate_years() -> pd.DataFrame:
    years = pd.DataFrame({"monsoon_year": list(range(START_MONSOON_YEAR, END_YEAR + 1))})
    years["year"] = years["monsoon_year"]
    years["hydrological_window"] = years["monsoon_year"].map(lambda y: f"{int(y)}-06_to_{int(y) + 1}-05")
    merged = years.merge(parse_oni(), on="year", how="left").merge(parse_dmi(), on="year", how="left")
    merged = merged.drop(columns=["year"])
    dmi_values = merged["dmi_jjas_mean"].dropna()
    dmi_low = float(dmi_values.quantile(1 / 3))
    dmi_high = float(dmi_values.quantile(2 / 3))
    merged["el_nino_monsoon"] = merged["oni_jja_jas_mean"] >= ONI_EL_NINO_THRESHOLD
    merged["la_nina_monsoon"] = merged["oni_jja_jas_mean"] <= -ONI_EL_NINO_THRESHOLD
    merged["dmi_lower_tercile_threshold"] = dmi_low
    merged["dmi_upper_tercile_threshold"] = dmi_high
    merged["dmi_tercile_class"] = np.select(
        [
            merged["dmi_jjas_mean"] <= dmi_low,
            merged["dmi_jjas_mean"] >= dmi_high,
        ],
        ["low_dmi", "high_dmi"],
        default="mid_dmi",
    )
    merged["monsoon_suppressing_year"] = merged["el_nino_monsoon"]
    merged["suppressing_class"] = np.where(
        merged["monsoon_suppressing_year"], "monsoon_suppressing", "non_suppressing"
    )
    merged["driver_class"] = merged.apply(classify_driver, axis=1)
    bool_cols = [
        "el_nino_monsoon",
        "la_nina_monsoon",
        "monsoon_suppressing_year",
    ]
    merged[bool_cols] = merged[bool_cols].astype(int)
    return merged


def median_for(matched: pd.DataFrame, col: str) -> str:
    values = pd.to_numeric(matched[col], errors="coerce").dropna()
    if values.empty:
        return ""
    return round(float(values.median()), 6)


def summarize_group(subset: pd.DataFrame, subset_name: str, grouping: str, group_col: str) -> list[dict[str, object]]:
    rows = []
    for group, group_df in subset.groupby(group_col, dropna=False):
        matched = group_df[group_df["matched"]].copy()
        count = len(group_df)
        matched_count = len(matched)
        flash_count = int(pd.to_numeric(group_df["upstream_flash_flag"], errors="coerce").fillna(0).sum())
        rows.append(
            {
                "subset": subset_name,
                "grouping": grouping,
                "climate_group": group,
                "event_edge_opportunities": count,
                "matched_event_edges": matched_count,
                "matched_fraction": "" if count == 0 else round(matched_count / count, 6),
                "median_onset_lag_days": median_for(matched, "onset_lag_days"),
                "median_severity_ratio": median_for(matched, "severity_ratio_downstream_upstream"),
                "median_duration_ratio": median_for(matched, "duration_ratio_downstream_upstream"),
                "flash_event_edges": flash_count,
                "slow_event_edges": count - flash_count,
                "source_monsoon_years": ";".join(
                    str(int(y)) for y in sorted(group_df["upstream_monsoon_year"].dropna().unique())
                ),
            }
        )
    return rows


def summarize(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = [
        ("all_events", enriched),
        ("monsoon_start_events", enriched[enriched["upstream_month"].isin(MONSOON_MONTHS)]),
    ]
    for subset_name, subset in subsets:
        rows.extend(summarize_group(subset, subset_name, "suppressing_binary", "suppressing_class"))
        rows.extend(summarize_group(subset, subset_name, "driver_class", "driver_class"))
    return pd.DataFrame(rows)


def year_level_summary(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    subsets = [
        ("all_events", enriched),
        ("monsoon_start_events", enriched[enriched["upstream_month"].isin(MONSOON_MONTHS)]),
    ]
    for subset_name, subset in subsets:
        for year, group in subset.groupby("monsoon_year", dropna=False):
            count = len(group)
            matched = int(group["matched"].sum())
            rows.append(
                {
                    "subset": subset_name,
                    "monsoon_year": int(year),
                    "suppressing_class": group["suppressing_class"].iloc[0],
                    "monsoon_suppressing_year": int(group["monsoon_suppressing_year"].iloc[0]),
                    "event_edge_opportunities": count,
                    "matched_event_edges": matched,
                    "matched_fraction": matched / count if count else math.nan,
                }
            )
    return pd.DataFrame(rows)


def one_year_test(year_summary: pd.DataFrame, subset: str) -> dict[str, object]:
    data = year_summary[year_summary["subset"] == subset].dropna(subset=["matched_fraction"]).copy()
    supp = data[data["monsoon_suppressing_year"] == 1]["matched_fraction"].to_numpy(dtype=float)
    other = data[data["monsoon_suppressing_year"] == 0]["matched_fraction"].to_numpy(dtype=float)
    if len(supp) and len(other):
        u_stat, p_value = stats.mannwhitneyu(supp, other, alternative="greater")
    else:
        u_stat, p_value = math.nan, math.nan
    return {
        "subset": subset,
        "suppressing_years_n": int(len(supp)),
        "other_years_n": int(len(other)),
        "suppressing_mean_matched_fraction": float(np.nanmean(supp)) if len(supp) else math.nan,
        "other_mean_matched_fraction": float(np.nanmean(other)) if len(other) else math.nan,
        "mean_difference_suppressing_minus_other": (
            float(np.nanmean(supp) - np.nanmean(other)) if len(supp) and len(other) else math.nan
        ),
        "suppressing_median_matched_fraction": float(np.nanmedian(supp)) if len(supp) else math.nan,
        "other_median_matched_fraction": float(np.nanmedian(other)) if len(other) else math.nan,
        "u_statistic": float(u_stat) if math.isfinite(float(u_stat)) else math.nan,
        "p_value_one_sided_suppressing_gt_other": float(p_value) if math.isfinite(float(p_value)) else math.nan,
    }


def year_level_tests(year_summary: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            one_year_test(year_summary, "all_events"),
            one_year_test(year_summary, "monsoon_start_events"),
        ]
    )


def leave_one_year_out(year_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset in ["all_events", "monsoon_start_events"]:
        data = year_summary[year_summary["subset"] == subset].copy()
        for removed_year in sorted(data["monsoon_year"].unique()):
            reduced = data[data["monsoon_year"] != removed_year]
            test = one_year_test(reduced, subset)
            test["removed_monsoon_year"] = int(removed_year)
            test["removed_year_class"] = data.loc[
                data["monsoon_year"] == removed_year, "suppressing_class"
            ].iloc[0]
            rows.append(test)
    return pd.DataFrame(rows)


def climate_mixed_model(enriched: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if BinomialBayesMixedGLM is None:
        return pd.DataFrame(
            [
                {
                    "subset": "all_events",
                    "model": "event_logistic_mixed_vb",
                    "term": "MODEL_FIT_WARNING",
                    "warning": "BinomialBayesMixedGLM is not available.",
                }
            ]
        )
    subsets = [
        ("all_events", enriched),
        ("monsoon_start_events", enriched[enriched["upstream_month"].isin(MONSOON_MONTHS)]),
    ]
    for subset_name, subset in subsets:
        model_df = subset.dropna(
            subset=["matched", "monsoon_suppressing_year", "upstream_gauge_id", "downstream_gauge_id", "monsoon_year"]
        ).copy()
        model_df["matched_int"] = model_df["matched"].astype(int)
        model_df["edge_id"] = model_df["upstream_gauge_id"].astype(str) + "_" + model_df["downstream_gauge_id"].astype(str)
        formula = "matched_int ~ monsoon_suppressing_year"
        vc_formulas = {
            "edge": "0 + C(edge_id)",
            "upstream": "0 + C(upstream_gauge_id)",
            "downstream": "0 + C(downstream_gauge_id)",
            "monsoon_year": "0 + C(monsoon_year)",
        }
        try:
            model = BinomialBayesMixedGLM.from_formula(formula, vc_formulas, model_df)
            result = model.fit_vb()
            for term, coef, se in zip(model.exog_names, result.fe_mean, result.fe_sd):
                coef = float(coef)
                se = float(se)
                rows.append(
                    {
                        "subset": subset_name,
                        "model": "event_logistic_mixed_vb_crossed_node_year_re",
                        "term": term,
                        "coef": coef,
                        "se": se,
                        "ci_lower": coef - 1.96 * se,
                        "ci_upper": coef + 1.96 * se,
                        "odds_ratio": math.exp(coef),
                        "or_ci_lower": math.exp(coef - 1.96 * se),
                        "or_ci_upper": math.exp(coef + 1.96 * se),
                        "n_event_edges": len(model_df),
                    }
                )
        except Exception as exc:
            rows.append(
                {
                    "subset": subset_name,
                    "model": "event_logistic_mixed_vb_crossed_node_year_re",
                    "term": "MODEL_FIT_WARNING",
                    "warning": str(exc),
                    "n_event_edges": len(model_df),
                }
            )
    return pd.DataFrame(rows)


def row_line(summary: pd.DataFrame, subset: str, climate_group: str) -> str:
    row = summary[
        (summary["subset"] == subset)
        & (summary["grouping"] == "suppressing_binary")
        & (summary["climate_group"] == climate_group)
    ]
    if row.empty:
        return f"- `{subset}` `{climate_group}`: no event-edge opportunities."
    r = row.iloc[0]
    return (
        f"- `{subset}` `{climate_group}`: matched fraction {r['matched_fraction']}; "
        f"median lag {r['median_onset_lag_days']} days; "
        f"median severity ratio {r['median_severity_ratio']}; "
        f"event-edge opportunities {r['event_edge_opportunities']}."
    )


def test_line(year_tests: pd.DataFrame, subset: str) -> str:
    row = year_tests[year_tests["subset"] == subset]
    if row.empty:
        return f"- `{subset}`: year-level test unavailable."
    r = row.iloc[0]
    return (
        f"- `{subset}`: year-level mean matched fraction {r['suppressing_mean_matched_fraction']:.3f} "
        f"vs {r['other_mean_matched_fraction']:.3f}; difference "
        f"{r['mean_difference_suppressing_minus_other']:.3f}; "
        f"one-sided MWU p {r['p_value_one_sided_suppressing_gt_other']:.4g}; "
        f"n {int(r['suppressing_years_n'])} vs {int(r['other_years_n'])} years."
    )


def loyo_line(loyo: pd.DataFrame, subset: str) -> str:
    data = loyo[loyo["subset"] == subset]
    if data.empty:
        return f"- `{subset}`: leave-one-year-out unavailable."
    diffs = data["mean_difference_suppressing_minus_other"].astype(float)
    pvals = data["p_value_one_sided_suppressing_gt_other"].astype(float)
    return (
        f"- `{subset}` leave-one-year-out: differences range {diffs.min():.3f} to {diffs.max():.3f}; "
        f"all positive = {bool((diffs > 0).all())}; p-value range {pvals.min():.4g} to {pvals.max():.4g}."
    )


def mixed_line(mixed: pd.DataFrame, subset: str) -> str:
    row = mixed[(mixed["subset"] == subset) & (mixed["term"] == "monsoon_suppressing_year")]
    if row.empty:
        return f"- `{subset}` mixed model: ENSO term unavailable."
    r = row.iloc[0]
    return (
        f"- `{subset}` mixed model with edge, upstream-gauge, downstream-gauge, and monsoon-year random intercepts: "
        f"coef {r['coef']:.3f}, CI [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}], "
        f"OR {r['odds_ratio']:.3f}."
    )


def main(match_label: str = "q80", output_label: str | None = None) -> int:
    if output_label is None:
        output_label = match_label
    matches_csv = input_matches_path(match_label)
    out_matches, out_summary, out_year_summary, out_year_test, out_loyo, out_mixed, qa_md = output_paths(output_label)
    years = climate_years()
    years.to_csv(OUT_YEARS, index=False, float_format="%.6f")

    matches = pd.read_csv(matches_csv)
    matches["upstream_start_date"] = pd.to_datetime(matches["upstream_start_date"], errors="coerce")
    matches["upstream_calendar_year"] = matches["upstream_start_date"].dt.year
    matches["upstream_month"] = matches["upstream_start_date"].dt.month
    matches["upstream_monsoon_year"] = np.where(
        matches["upstream_month"] >= 6,
        matches["upstream_calendar_year"],
        matches["upstream_calendar_year"] - 1,
    )
    matches["matched"] = matches["downstream_event_id"].notna() & (matches["downstream_event_id"].astype(str) != "")
    enriched = matches.merge(years, left_on="upstream_monsoon_year", right_on="monsoon_year", how="left")
    enriched.to_csv(out_matches, index=False, float_format="%.6f")

    climate_linked = enriched[enriched["suppressing_class"].notna()].copy()
    summary = summarize(climate_linked)
    summary.to_csv(out_summary, index=False)
    if output_label == "q80":
        # Legacy filename retained so existing figure/storage scripts keep working.
        summary.to_csv(
            ROOT / "data" / "processed" / "camels_ind_climate_conditioned_event_propagation_q80.csv",
            index=False,
        )
    year_summary = year_level_summary(climate_linked)
    year_summary.to_csv(out_year_summary, index=False, float_format="%.6f")
    year_tests = year_level_tests(year_summary)
    year_tests.to_csv(out_year_test, index=False, float_format="%.6f")
    loyo = leave_one_year_out(year_summary)
    loyo.to_csv(out_loyo, index=False, float_format="%.6f")
    mixed = climate_mixed_model(climate_linked)
    mixed.to_csv(out_mixed, index=False, float_format="%.6f")

    suppressing_years = years[years["monsoon_suppressing_year"] == 1]
    qa_md.write_text(
        "\n".join(
            [
                f"# CAMELS-IND Climate Conditioning {output_label.upper()} QA Note",
                "",
                "Date built: 2026-06-03",
                "",
                f"Task: Add climate-driver conditioning for monsoon-suppressing years using match label `{match_label}` and output label `{output_label}`.",
                "",
                "## Method",
                "",
                "I classified monsoon years using official open ONI and DMI index files and aligned events by hydrological response year. ONI is the mean CPC anomaly across JJA and JAS seasons. The first-pass monsoon-suppressing screen is ENSO-only: ONI >= 0.5. DMI is retained as a pinned JJAS monthly-mean sensitivity context, split into data-derived lower/middle/upper terciles; it is not used in the first-pass suppressing binary. Event summaries use the upstream event's monsoon year, where June Y through May Y+1 is assigned to monsoon year Y.",
                "",
                "## Sources",
                "",
                f"- ONI: `{ONI_SOURCE}`; local SHA-256 `{sha256(ONI_RAW)}`.",
                f"- DMI: `{DMI_SOURCE}`; local SHA-256 `{sha256(DMI_RAW)}`.",
                "",
                "## Outputs",
                "",
                "- `data/processed/camels_ind_monsoon_climate_years.csv`",
                f"- `data/processed/camels_ind_event_matches_climate_{output_label}.csv`",
                f"- `data/processed/camels_ind_climate_conditioned_event_coherence_{output_label}.csv`",
                f"- `data/processed/camels_ind_climate_year_level_matched_fraction_{output_label}.csv`",
                f"- `data/processed/camels_ind_climate_year_level_tests_{output_label}.csv`",
                f"- `data/processed/camels_ind_climate_leave_one_year_out_{output_label}.csv`",
                f"- `data/processed/camels_ind_climate_mixed_model_{output_label}.csv`",
                "",
                "## Counts",
                "",
                f"- Monsoon years classified: {len(years)} ({START_MONSOON_YEAR}-{END_YEAR})",
                f"- First-pass ENSO-suppressing monsoon years: {len(suppressing_years)}",
                f"- DMI lower-tercile threshold: {float(years['dmi_lower_tercile_threshold'].iloc[0]):.6f}",
                f"- DMI upper-tercile threshold: {float(years['dmi_upper_tercile_threshold'].iloc[0]):.6f}",
                f"- Event-edge opportunities with climate classification: {len(climate_linked)}",
                f"- Monsoon-start event-edge opportunities: {int(climate_linked['upstream_month'].isin(MONSOON_MONTHS).sum())}",
                "",
                "## Binary Climate Summary",
                "",
                row_line(summary, "all_events", "monsoon_suppressing"),
                row_line(summary, "all_events", "non_suppressing"),
                row_line(summary, "monsoon_start_events", "monsoon_suppressing"),
                row_line(summary, "monsoon_start_events", "non_suppressing"),
                "",
                "## Year-Level Inference",
                "",
                test_line(year_tests, "all_events"),
                test_line(year_tests, "monsoon_start_events"),
                loyo_line(loyo, "all_events"),
                loyo_line(loyo, "monsoon_start_events"),
                mixed_line(mixed, "all_events"),
                mixed_line(mixed, "monsoon_start_events"),
                "",
                "## Caution",
                "",
                "The event-pooled matched fractions are descriptive because event opportunities are clustered within monsoon years and edges. Use the year-level tests, leave-one-year-out stability, and the mixed model with edge, upstream-gauge, downstream-gauge, and monsoon-year random intercepts for inference. The Q80 El Nino x DMI offset sensitivity is reported separately; EQUINOO should be added only if a reproducible open index is selected.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    all_supp = summary[
        (summary["subset"] == "all_events")
        & (summary["grouping"] == "suppressing_binary")
        & (summary["climate_group"] == "monsoon_suppressing")
    ].iloc[0]
    print(
        f"output_label={output_label} match_label={match_label} years="
        f"{len(years)} suppressing={len(suppressing_years)} "
        f"event_edges={len(climate_linked)} "
        f"all_suppressing_matched_fraction={all_supp['matched_fraction']}"
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match-label", default="q80", help="Input match-file label.")
    parser.add_argument("--output-label", default=None, help="Output label for climate files.")
    args = parser.parse_args()
    raise SystemExit(main(match_label=args.match_label, output_label=args.output_label))
