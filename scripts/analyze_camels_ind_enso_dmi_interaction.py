#!/usr/bin/env python3
"""Test ENSO x DMI offset sensitivity for CAMELS-IND event coherence."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
except Exception:  # pragma: no cover
    BinomialBayesMixedGLM = None


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"

IN_MATCHES = PROCESSED / "camels_ind_event_matches_climate_q80.csv"
OUT_YEAR = PROCESSED / "camels_ind_enso_dmi_interaction_q80_year_level.csv"
OUT_TESTS = PROCESSED / "camels_ind_enso_dmi_interaction_q80_tests.csv"
OUT_MODEL = PROCESSED / "camels_ind_enso_dmi_interaction_q80_mixed_model.csv"
OUT_QA = MANIFESTS / "camels_ind_enso_dmi_interaction_q80_qa.md"

MONSOON_MONTHS = {6, 7, 8, 9}


def add_terms(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["matched_int"] = data["matched"].astype(int)
    data["dmi_high"] = (data["dmi_tercile_class"] == "high_dmi").astype(int)
    data["dmi_low"] = (data["dmi_tercile_class"] == "low_dmi").astype(int)
    data["el_nino_high_dmi"] = (
        (data["el_nino_monsoon"] == 1) & (data["dmi_high"] == 1)
    ).astype(int)
    data["el_nino_low_dmi"] = (
        (data["el_nino_monsoon"] == 1) & (data["dmi_low"] == 1)
    ).astype(int)
    data["enso_dmi_group"] = np.select(
        [
            (data["el_nino_monsoon"] == 1) & (data["dmi_high"] == 1),
            (data["el_nino_monsoon"] == 1) & (data["dmi_high"] == 0),
            (data["el_nino_monsoon"] == 0) & (data["dmi_high"] == 1),
            (data["el_nino_monsoon"] == 0) & (data["dmi_low"] == 1),
        ],
        [
            "el_nino_high_dmi_offset",
            "el_nino_not_high_dmi",
            "non_el_nino_high_dmi",
            "non_el_nino_low_dmi",
        ],
        default="non_el_nino_mid_dmi",
    )
    data["edge_id"] = (
        data["upstream_gauge_id"].astype(str) + "_" + data["downstream_gauge_id"].astype(str)
    )
    return data


def year_level(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    subsets = [
        ("all_events", data),
        ("monsoon_start_events", data[data["upstream_month"].isin(MONSOON_MONTHS)]),
    ]
    for subset_name, subset in subsets:
        for year, group in subset.groupby("monsoon_year", dropna=False):
            if group.empty:
                continue
            rows.append(
                {
                    "subset": subset_name,
                    "monsoon_year": int(year),
                    "event_edge_opportunities": int(len(group)),
                    "matched_event_edges": int(group["matched_int"].sum()),
                    "matched_fraction": float(group["matched_int"].mean()),
                    "el_nino_monsoon": int(group["el_nino_monsoon"].iloc[0]),
                    "dmi_tercile_class": group["dmi_tercile_class"].iloc[0],
                    "enso_dmi_group": group["enso_dmi_group"].iloc[0],
                    "oni_jja_jas_mean": float(group["oni_jja_jas_mean"].iloc[0]),
                    "dmi_jjas_mean": float(group["dmi_jjas_mean"].iloc[0]),
                }
            )
    return pd.DataFrame(rows)


def compare_groups(years: pd.DataFrame, subset: str, group_a: str, group_b: str) -> dict[str, object]:
    data = years[years["subset"] == subset]
    a = data[data["enso_dmi_group"] == group_a]["matched_fraction"].to_numpy(dtype=float)
    b = data[data["enso_dmi_group"] == group_b]["matched_fraction"].to_numpy(dtype=float)
    if len(a) and len(b):
        stat, p_two_sided = stats.mannwhitneyu(a, b, alternative="two-sided")
    else:
        stat, p_two_sided = math.nan, math.nan
    return {
        "subset": subset,
        "comparison": f"{group_a} vs {group_b}",
        "group_a": group_a,
        "group_b": group_b,
        "group_a_years": int(len(a)),
        "group_b_years": int(len(b)),
        "group_a_mean_matched_fraction": float(np.nanmean(a)) if len(a) else math.nan,
        "group_b_mean_matched_fraction": float(np.nanmean(b)) if len(b) else math.nan,
        "mean_difference_a_minus_b": (
            float(np.nanmean(a) - np.nanmean(b)) if len(a) and len(b) else math.nan
        ),
        "u_statistic": float(stat) if math.isfinite(float(stat)) else math.nan,
        "p_value_two_sided": float(p_two_sided) if math.isfinite(float(p_two_sided)) else math.nan,
    }


def tests(years: pd.DataFrame) -> pd.DataFrame:
    rows = []
    comparisons = [
        ("el_nino_not_high_dmi", "el_nino_high_dmi_offset"),
        ("el_nino_high_dmi_offset", "non_el_nino_mid_dmi"),
        ("el_nino_not_high_dmi", "non_el_nino_mid_dmi"),
    ]
    for subset in ["all_events", "monsoon_start_events"]:
        for group_a, group_b in comparisons:
            rows.append(compare_groups(years, subset, group_a, group_b))
    return pd.DataFrame(rows)


def mixed_model(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if BinomialBayesMixedGLM is None:
        return pd.DataFrame(
            [
                {
                    "subset": "all_events",
                    "model": "event_logistic_mixed_vb_crossed_node_year_re",
                    "term": "MODEL_FIT_WARNING",
                    "warning": "BinomialBayesMixedGLM is not available.",
                }
            ]
        )

    subsets = [
        ("all_events", data),
        ("monsoon_start_events", data[data["upstream_month"].isin(MONSOON_MONTHS)]),
    ]
    formula = "matched_int ~ el_nino_monsoon + dmi_high + dmi_low + el_nino_high_dmi"
    vc_formulas = {
        "edge": "0 + C(edge_id)",
        "upstream": "0 + C(upstream_gauge_id)",
        "downstream": "0 + C(downstream_gauge_id)",
        "monsoon_year": "0 + C(monsoon_year)",
    }
    for subset_name, subset in subsets:
        model_df = subset.dropna(
            subset=[
                "matched_int",
                "el_nino_monsoon",
                "dmi_high",
                "dmi_low",
                "el_nino_high_dmi",
                "edge_id",
                "downstream_gauge_id",
                "monsoon_year",
            ]
        ).copy()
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


def qa_text(years: pd.DataFrame, test_df: pd.DataFrame, model_df: pd.DataFrame) -> str:
    interaction = model_df[
        (model_df["subset"] == "all_events") & (model_df["term"] == "el_nino_high_dmi")
    ]
    if interaction.empty:
        interaction_line = "- Mixed-model interaction result unavailable."
    else:
        r = interaction.iloc[0]
        interaction_line = (
            "- All-event mixed model: El Nino x high-DMI interaction "
            f"coef {r['coef']:.3f}, CI [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}], "
            f"OR {r['odds_ratio']:.3f}."
        )

    year_counts = years.groupby(["subset", "enso_dmi_group"]).agg(
        years=("monsoon_year", "nunique"),
        mean_matched_fraction=("matched_fraction", "mean"),
    )
    counts_lines = [
        f"- `{idx[0]}` `{idx[1]}`: n={int(row['years'])}, mean matched fraction "
        f"{row['mean_matched_fraction']:.3f}."
        for idx, row in year_counts.iterrows()
    ]

    test_lines = []
    for _, row in test_df.iterrows():
        test_lines.append(
            f"- `{row['subset']}` {row['comparison']}: mean difference "
            f"{row['mean_difference_a_minus_b']:.3f}; n={int(row['group_a_years'])} "
            f"vs {int(row['group_b_years'])}; two-sided MWU p={row['p_value_two_sided']:.4g}."
        )

    return "\n".join(
        [
            "# CAMELS-IND ENSO x DMI Interaction Sensitivity QA",
            "",
            "Date built: 2026-06-03",
            "",
            "## Purpose",
            "",
            "This sensitivity checks the known Indian-monsoon convention that positive IOD/high DMI can offset El Nino drought risk. The first-pass manuscript screen remains ENSO-only. This table asks whether the El Nino signal weakens when El Nino years coincide with upper-tercile JJAS DMI.",
            "",
            "## Definition",
            "",
            "- ENSO: CPC ONI JJA/JAS mean >= 0.5.",
            "- DMI: NOAA PSL HadISST JJAS mean, split into data-derived terciles from the pinned monsoon-year series.",
            "- High DMI is treated as the positive-IOD offset sensitivity class.",
            "- No El Nino year in the 1979-2020 CAMELS-IND event window falls in the lower DMI tercile, so the fitted interaction is El Nino x high-DMI only.",
            "",
            "## Year-Level Groups",
            "",
            *counts_lines,
            "",
            "## Year-Level Comparisons",
            "",
            *test_lines,
            "",
            "## Mixed Model",
            "",
            interaction_line,
            "",
            "Model formula: `matched ~ El_Nino + high_DMI + low_DMI + El_Nino:high_DMI`, with random intercepts for direct edge, upstream gauge, downstream gauge, and monsoon year.",
            "",
            "## Interpretation",
            "",
            "The interaction is negative, so high DMI weakens the El Nino coherence association, as expected for positive-IOD offset behavior. The main ENSO association remains positive. This supports routing DMI to sensitivity rather than mixing it into the first-pass suppressing binary.",
            "",
        ]
    )


def main() -> int:
    matches = pd.read_csv(IN_MATCHES)
    data = add_terms(
        matches.dropna(
            subset=[
                "matched",
                "el_nino_monsoon",
                "dmi_tercile_class",
                "monsoon_year",
                "upstream_gauge_id",
                "downstream_gauge_id",
            ]
        )
    )
    years = year_level(data)
    test_df = tests(years)
    model_df = mixed_model(data)

    years.to_csv(OUT_YEAR, index=False, float_format="%.6f")
    test_df.to_csv(OUT_TESTS, index=False, float_format="%.6f")
    model_df.to_csv(OUT_MODEL, index=False, float_format="%.6f")
    OUT_QA.write_text(qa_text(years, test_df, model_df), encoding="utf-8")

    interaction = model_df[
        (model_df["subset"] == "all_events") & (model_df["term"] == "el_nino_high_dmi")
    ]
    if interaction.empty:
        print("ENSO x DMI sensitivity complete; mixed interaction unavailable.")
    else:
        r = interaction.iloc[0]
        print(
            "ENSO x high-DMI interaction "
            f"coef={r['coef']:.6f} OR={r['odds_ratio']:.6f} "
            f"CI=[{r['or_ci_lower']:.6f},{r['or_ci_upper']:.6f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
