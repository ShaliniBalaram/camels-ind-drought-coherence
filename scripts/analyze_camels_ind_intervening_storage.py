#!/usr/bin/env python3
"""Run CAMELS-IND intervening-storage human-influence tests for Q80 events."""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/camels_ind_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/camels_ind_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.genmod.families import Binomial
from statsmodels.stats.outliers_influence import variance_inflation_factor

try:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
except Exception:  # pragma: no cover - exercised only if statsmodels changes API.
    BinomialBayesMixedGLM = None


ROOT = Path(__file__).resolve().parents[1]
ATTR_DIR = (
    ROOT
    / "data"
    / "raw"
    / "camels_ind"
    / "CAMELS_IND_Catchments_Streamflow_Sufficient"
    / "attributes_csv"
)
NESTED_CSV = ROOT / "data" / "processed" / "camels_ind_direct_nested_edges.csv"
EDGE_METRICS_CSV = ROOT / "data" / "processed" / "camels_ind_event_edge_metrics_q80.csv"
EVENTS_CSV = ROOT / "data" / "processed" / "camels_ind_threshold_events_q80.csv"
CLIMATE_MATCHES_CSV = ROOT / "data" / "processed" / "camels_ind_event_matches_climate_q80.csv"
RAW_MATCHES_CSV = ROOT / "data" / "processed" / "camels_ind_event_matches_q80.csv"

OUT_EDGE_TABLE = ROOT / "data" / "processed" / "camels_ind_intervening_storage_edges_q80.csv"
OUT_EVENT_TABLE = ROOT / "data" / "processed" / "camels_ind_intervening_storage_event_table_q80.csv"
OUT_EDGE_MODEL = ROOT / "data" / "processed" / "camels_ind_intervening_storage_edge_glm_q80.csv"
OUT_VIF = ROOT / "data" / "processed" / "camels_ind_intervening_storage_vif_q80.csv"
OUT_EVENT_MODEL = ROOT / "data" / "processed" / "camels_ind_intervening_storage_event_model_q80.csv"
OUT_UNMATCHED = ROOT / "data" / "processed" / "camels_ind_intervening_storage_unmatched_test_q80.csv"
QA_MD = ROOT / "data" / "manifests" / "camels_ind_intervening_storage_human_tests_q80_qa.md"
OUT_FIG_PNG = ROOT / "figures" / "figure_camels_ind_intervening_storage_tests_q80.png"
OUT_FIG_SVG = ROOT / "figures" / "figure_camels_ind_intervening_storage_tests_q80.svg"

EPS = 1.0e-9


def normalize_gid(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype(str)


def read_attr(name: str) -> pd.DataFrame:
    df = pd.read_csv(ATTR_DIR / name)
    df["gauge_id"] = normalize_gid(df["gauge_id"])
    return df.set_index("gauge_id")


def zscore(series: pd.Series) -> tuple[pd.Series, float, float]:
    values = pd.to_numeric(series, errors="coerce")
    mean = float(values.mean(skipna=True))
    sd = float(values.std(skipna=True, ddof=0))
    if not math.isfinite(sd) or sd == 0.0:
        sd = 1.0
    return (values - mean) / sd, mean, sd


def safe_log1p(series: pd.Series) -> pd.Series:
    return np.log1p(pd.to_numeric(series, errors="coerce").clip(lower=0.0))


def ci_from_coef_se(coef: float, se: float) -> tuple[float, float, float]:
    if not math.isfinite(coef) or not math.isfinite(se) or se <= 0.0:
        return math.nan, math.nan, math.nan
    z = coef / se
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return coef - 1.96 * se, coef + 1.96 * se, p


def coefficient_rows(result, model_name: str, covariance: str) -> list[dict[str, object]]:
    rows = []
    for term in result.params.index:
        coef = float(result.params[term])
        se = float(result.bse[term])
        ci_low, ci_high, p_value = ci_from_coef_se(coef, se)
        rows.append(
            {
                "model": model_name,
                "covariance": covariance,
                "term": term,
                "coef": coef,
                "se": se,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "p_value": p_value,
            }
        )
    return rows


def fit_clustered_glm(endog, x: pd.DataFrame, groups: pd.Series):
    model = sm.GLM(endog, x, family=Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups.astype(str)})


def build_edge_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    anth = read_attr("camels_ind_anth.csv")
    clim = read_attr("camels_ind_clim.csv")
    hydro = read_attr("camels_ind_hydro.csv")

    nested = pd.read_csv(NESTED_CSV)
    edge_metrics = pd.read_csv(EDGE_METRICS_CSV)
    for df in [nested, edge_metrics]:
        df["upstream_gauge_id"] = normalize_gid(df["upstream_gauge_id"])
        df["downstream_gauge_id"] = normalize_gid(df["downstream_gauge_id"])

    edge = nested.merge(
        edge_metrics,
        on=["upstream_gauge_id", "downstream_gauge_id"],
        how="left",
        suffixes=("", "_event"),
    )
    edge["edge_id"] = edge["upstream_gauge_id"] + "_" + edge["downstream_gauge_id"]

    for side, id_col in [("u", "upstream_gauge_id"), ("d", "downstream_gauge_id")]:
        for col in ["total_storage", "num_dams", "res_store_sum"]:
            edge[f"{side}_{col}"] = pd.to_numeric(edge[id_col].map(anth[col]), errors="coerce")
        for col in ["mean_anum_flow", "bfi"]:
            edge[f"{side}_{col}"] = pd.to_numeric(edge[id_col].map(hydro[col]), errors="coerce")
        edge[f"{side}_aridity_p_pet"] = pd.to_numeric(
            edge[id_col].map(clim["aridity_p_pet"]), errors="coerce"
        )

    edge["upstream_area_km2"] = pd.to_numeric(edge["upstream_area_km2_geom"], errors="coerce")
    edge["downstream_area_km2"] = pd.to_numeric(edge["downstream_area_km2_geom"], errors="coerce")
    edge["interv_area_km2"] = (edge["downstream_area_km2"] - edge["upstream_area_km2"]).clip(lower=EPS)
    edge["path_proxy_km"] = np.sqrt(edge["interv_area_km2"])
    edge["log_path_proxy"] = np.log1p(edge["path_proxy_km"])
    edge["area_ratio"] = pd.to_numeric(edge["area_ratio_downstream_to_upstream"], errors="coerce")
    edge["log_area_ratio"] = np.log(edge["area_ratio"].clip(lower=EPS))

    edge["storage_decrease_flag"] = (edge["d_total_storage"] < edge["u_total_storage"]).astype(int)
    edge["dam_count_decrease_flag"] = (edge["d_num_dams"] < edge["u_num_dams"]).astype(int)
    edge["interv_storage_mcm"] = ((edge["d_total_storage"] - edge["u_total_storage"]) / 1.0e6).clip(
        lower=0.0
    )
    edge["interv_dams"] = (edge["d_num_dams"] - edge["u_num_dams"]).clip(lower=0.0)
    edge["interv_res_store_sum"] = (edge["d_res_store_sum"] - edge["u_res_store_sum"]).clip(lower=0.0)
    edge["interv_runoff_mcm"] = edge["d_mean_anum_flow"] - edge["u_mean_anum_flow"]
    edge["interv_DOR"] = np.where(
        edge["d_mean_anum_flow"] > 0.0,
        edge["interv_storage_mcm"] / edge["d_mean_anum_flow"],
        np.nan,
    )
    edge["interv_DOR_loc"] = np.where(
        edge["interv_runoff_mcm"] > EPS,
        edge["interv_storage_mcm"] / edge["interv_runoff_mcm"],
        np.nan,
    )
    edge["log1p_interv_DOR"] = safe_log1p(edge["interv_DOR"])
    edge["aridity_d"] = edge["d_aridity_p_pet"]
    edge["bfi_d"] = edge["d_bfi"]
    edge["aridity_d_z"], _, _ = zscore(edge["aridity_d"])
    edge["bfi_d_z"], _, _ = zscore(edge["bfi_d"])
    edge["log_path_proxy_z"], _, _ = zscore(edge["log_path_proxy"])

    mono_rows = []
    for attr in ["num_dams", "n_dams", "res_store_sum", "total_storage", "reservoir_index"]:
        if attr not in anth.columns:
            continue
        diffs = []
        for row in edge.itertuples():
            up = pd.to_numeric(anth.loc[row.upstream_gauge_id, attr], errors="coerce")
            down = pd.to_numeric(anth.loc[row.downstream_gauge_id, attr], errors="coerce")
            if pd.notna(up) and pd.notna(down):
                diffs.append(float(down - up))
        arr = np.array(diffs, dtype=float)
        mono_rows.append(
            {
                "attribute": attr,
                "valid_edges": int(np.isfinite(arr).sum()),
                "downstream_lt_upstream": int((arr < 0.0).sum()),
                "equal_edges": int((arr == 0.0).sum()),
                "median_downstream_minus_upstream": float(np.nanmedian(arr)) if arr.size else math.nan,
            }
        )

    keep_cols = [
        "edge_id",
        "upstream_gauge_id",
        "downstream_gauge_id",
        "upstream_basin",
        "downstream_basin",
        "upstream_area_km2",
        "downstream_area_km2",
        "interv_area_km2",
        "area_ratio",
        "log_area_ratio",
        "path_proxy_km",
        "log_path_proxy",
        "log_path_proxy_z",
        "u_total_storage",
        "d_total_storage",
        "interv_storage_mcm",
        "storage_decrease_flag",
        "u_num_dams",
        "d_num_dams",
        "interv_dams",
        "dam_count_decrease_flag",
        "u_mean_anum_flow",
        "d_mean_anum_flow",
        "interv_runoff_mcm",
        "interv_DOR",
        "interv_DOR_loc",
        "log1p_interv_DOR",
        "aridity_d",
        "aridity_d_z",
        "bfi_d",
        "bfi_d_z",
        "upstream_events",
        "matched_events",
        "unmatched_events",
        "matched_fraction",
        "buffering_fraction_unmatched",
        "median_onset_lag_days",
    ]
    return edge[keep_cols].copy(), pd.DataFrame(mono_rows)


def build_event_table(edge: pd.DataFrame) -> pd.DataFrame:
    matches_path = CLIMATE_MATCHES_CSV if CLIMATE_MATCHES_CSV.exists() else RAW_MATCHES_CSV
    matches = pd.read_csv(matches_path)
    events = pd.read_csv(EVENTS_CSV)
    for df in [matches]:
        df["upstream_gauge_id"] = normalize_gid(df["upstream_gauge_id"])
        df["downstream_gauge_id"] = normalize_gid(df["downstream_gauge_id"])
    events["gauge_id"] = normalize_gid(events["gauge_id"])

    event_cols = events[
        ["event_id", "duration_days", "severity_deficit", "mean_deficit", "flash_flag"]
    ].rename(
        columns={
            "event_id": "upstream_event_id",
            "duration_days": "upstream_duration_days",
            "severity_deficit": "upstream_severity_deficit",
            "mean_deficit": "upstream_mean_deficit",
            "flash_flag": "upstream_event_flash_flag",
        }
    )
    event = matches.merge(event_cols, on="upstream_event_id", how="left")
    event = event.merge(
        edge[
            [
                "edge_id",
                "upstream_gauge_id",
                "downstream_gauge_id",
                "downstream_basin",
                "interv_storage_mcm",
                "interv_dams",
                "interv_DOR",
                "interv_DOR_loc",
                "log1p_interv_DOR",
                "area_ratio",
                "log_area_ratio",
                "interv_area_km2",
                "path_proxy_km",
                "log_path_proxy",
                "log_path_proxy_z",
                "aridity_d",
                "aridity_d_z",
                "bfi_d",
                "bfi_d_z",
            ]
        ],
        on=["upstream_gauge_id", "downstream_gauge_id"],
        how="left",
    )
    if "matched" in event.columns:
        event["matched_int"] = (
            event["matched"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
        )
    else:
        event["matched_int"] = event["downstream_event_id"].notna().astype(int)
    event["upstream_flash_flag"] = pd.to_numeric(event["upstream_flash_flag"], errors="coerce").fillna(
        event["upstream_event_flash_flag"]
    )
    event["upstream_flash_flag"] = pd.to_numeric(event["upstream_flash_flag"], errors="coerce").fillna(0).astype(int)
    if "monsoon_suppressing_year" in event.columns:
        event["enso_suppressing"] = pd.to_numeric(
            event["monsoon_suppressing_year"], errors="coerce"
        ).fillna(0).astype(int)
    else:
        event["enso_suppressing"] = 0
    event["up_severity_log"] = safe_log1p(event["upstream_severity_deficit"])
    event["up_duration_log"] = safe_log1p(event["upstream_duration_days"])
    event["up_severity_log_z"], _, _ = zscore(event["up_severity_log"])
    event["up_duration_log_z"], _, _ = zscore(event["up_duration_log"])
    event["interv_DOR_x_up_severity_log_z"] = (
        event["log1p_interv_DOR"] * event["up_severity_log_z"]
    )
    return event


def fit_edge_model(edge: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictors = [
        "log1p_interv_DOR",
        "log_area_ratio",
        "aridity_d_z",
        "bfi_d_z",
        "log_path_proxy_z",
    ]
    model_df = edge.dropna(
        subset=["matched_events", "unmatched_events", "downstream_gauge_id", "downstream_basin"] + predictors
    ).copy()
    model_df = model_df[pd.to_numeric(model_df["upstream_events"], errors="coerce") > 0]
    y = np.column_stack(
        [
            pd.to_numeric(model_df["matched_events"], errors="coerce").to_numpy(),
            pd.to_numeric(model_df["unmatched_events"], errors="coerce").to_numpy(),
        ]
    )
    x = sm.add_constant(model_df[predictors], has_constant="add")
    base = sm.GLM(y, x, family=Binomial()).fit()

    rows = coefficient_rows(base, "edge_binomial_glm", "model_based")
    cluster_results = {}
    for label, group_col in [
        ("cluster_downstream_gauge", "downstream_gauge_id"),
        ("cluster_downstream_basin", "downstream_basin"),
    ]:
        try:
            cluster_results[label] = fit_clustered_glm(y, x, model_df[group_col])
            rows.extend(coefficient_rows(cluster_results[label], "edge_binomial_glm", label))
        except Exception as exc:
            rows.append(
                {
                    "model": "edge_binomial_glm",
                    "covariance": label,
                    "term": "MODEL_FIT_WARNING",
                    "coef": math.nan,
                    "se": math.nan,
                    "ci_lower": math.nan,
                    "ci_upper": math.nan,
                    "p_value": math.nan,
                    "warning": str(exc),
                }
            )

    max_rows = []
    for term in base.params.index:
        candidate_ses = [float(base.bse[term])]
        for result in cluster_results.values():
            if term in result.bse.index and math.isfinite(float(result.bse[term])):
                candidate_ses.append(float(result.bse[term]))
        max_se = max(candidate_ses)
        coef = float(base.params[term])
        ci_low, ci_high, p_value = ci_from_coef_se(coef, max_se)
        max_rows.append(
            {
                "model": "edge_binomial_glm",
                "covariance": "max_downstream_or_basin_cluster",
                "term": term,
                "coef": coef,
                "se": max_se,
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "p_value": p_value,
            }
        )
    rows.extend(max_rows)

    vif_rows = []
    vif_x = model_df[predictors].copy()
    for idx, term in enumerate(vif_x.columns):
        try:
            vif = float(variance_inflation_factor(vif_x.to_numpy(dtype=float), idx))
        except Exception:
            vif = math.nan
        vif_rows.append({"term": term, "vif": vif})

    return pd.DataFrame(rows), pd.DataFrame(vif_rows), model_df


def fit_event_model(event: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    predictors = [
        "log1p_interv_DOR",
        "up_severity_log_z",
        "interv_DOR_x_up_severity_log_z",
        "up_duration_log_z",
        "upstream_flash_flag",
        "enso_suppressing",
        "log_area_ratio",
        "aridity_d_z",
        "bfi_d_z",
        "log_path_proxy_z",
    ]
    model_df = event.dropna(
        subset=["matched_int", "edge_id", "downstream_gauge_id", "downstream_basin", "monsoon_year"] + predictors
    ).copy()
    model_df["matched_int"] = model_df["matched_int"].astype(int)

    rows: list[dict[str, object]] = []
    preferred = "event_logistic_glm_cluster_fallback"
    if BinomialBayesMixedGLM is not None:
        formula = (
            "matched_int ~ log1p_interv_DOR * up_severity_log_z + "
            "up_duration_log_z + upstream_flash_flag + enso_suppressing + "
            "log_area_ratio + aridity_d_z + bfi_d_z + log_path_proxy_z"
        )
        vc_formulas = {
            "edge": "0 + C(edge_id)",
            "upstream": "0 + C(upstream_gauge_id)",
            "downstream": "0 + C(downstream_gauge_id)",
            "monsoon_year": "0 + C(monsoon_year)",
        }
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = BinomialBayesMixedGLM.from_formula(formula, vc_formulas, model_df)
                result = model.fit_vb()
            preferred = "event_logistic_mixed_vb_crossed_node_year_re"
            for term, coef, se in zip(model.exog_names, result.fe_mean, result.fe_sd):
                coef = float(coef)
                se = float(se)
                rows.append(
                    {
                        "model": preferred,
                        "covariance": "vb_posterior",
                        "term": term,
                        "coef": coef,
                        "se": se,
                        "ci_lower": coef - 1.96 * se,
                        "ci_upper": coef + 1.96 * se,
                        "p_value": math.nan,
                    }
                )
        except Exception as exc:
            rows.append(
                {
                    "model": "event_logistic_mixed_vb_crossed_node_year_re",
                    "covariance": "vb_posterior",
                    "term": "MODEL_FIT_WARNING",
                    "coef": math.nan,
                    "se": math.nan,
                    "ci_lower": math.nan,
                    "ci_upper": math.nan,
                    "p_value": math.nan,
                    "warning": str(exc),
                }
            )

    if not preferred.startswith("event_logistic_mixed_vb"):
        x = sm.add_constant(model_df[predictors], has_constant="add")
        y = model_df["matched_int"]
        base = sm.GLM(y, x, family=Binomial()).fit()
        rows.extend(coefficient_rows(base, preferred, "model_based"))
        cluster_results = {}
        for label, group_col in [
            ("cluster_edge", "edge_id"),
            ("cluster_downstream_gauge", "downstream_gauge_id"),
            ("cluster_downstream_basin", "downstream_basin"),
            ("cluster_monsoon_year", "monsoon_year"),
        ]:
            try:
                cluster_results[label] = fit_clustered_glm(y, x, model_df[group_col])
                rows.extend(coefficient_rows(cluster_results[label], preferred, label))
            except Exception as exc:
                rows.append(
                    {
                        "model": preferred,
                        "covariance": label,
                        "term": "MODEL_FIT_WARNING",
                        "coef": math.nan,
                        "se": math.nan,
                        "ci_lower": math.nan,
                        "ci_upper": math.nan,
                        "p_value": math.nan,
                        "warning": str(exc),
                    }
                )
        for term in base.params.index:
            candidate_ses = [float(base.bse[term])]
            for result in cluster_results.values():
                if term in result.bse.index and math.isfinite(float(result.bse[term])):
                    candidate_ses.append(float(result.bse[term]))
            max_se = max(candidate_ses)
            coef = float(base.params[term])
            ci_low, ci_high, p_value = ci_from_coef_se(coef, max_se)
            rows.append(
                {
                    "model": preferred,
                    "covariance": "max_edge_downstream_basin_or_year_cluster",
                    "term": term,
                    "coef": coef,
                    "se": max_se,
                    "ci_lower": ci_low,
                    "ci_upper": ci_high,
                    "p_value": p_value,
                }
            )
    return pd.DataFrame(rows), model_df, preferred


def descriptive_unmatched_test(event: pd.DataFrame) -> pd.DataFrame:
    matched_vals = pd.to_numeric(
        event.loc[event["matched_int"] == 1, "interv_DOR"], errors="coerce"
    ).dropna()
    unmatched_vals = pd.to_numeric(
        event.loc[event["matched_int"] == 0, "interv_DOR"], errors="coerce"
    ).dropna()
    return pd.DataFrame(
        [
            {
                "summary": "event_weighted_descriptive_only",
                "inferential_status": "not_an_independent_test_intervening_DOR_is_constant_within_edge",
                "matched_n": int(len(matched_vals)),
                "unmatched_n": int(len(unmatched_vals)),
                "matched_median_interv_DOR": float(matched_vals.median()) if len(matched_vals) else math.nan,
                "unmatched_median_interv_DOR": float(unmatched_vals.median()) if len(unmatched_vals) else math.nan,
                "matched_mean_interv_DOR": float(matched_vals.mean()) if len(matched_vals) else math.nan,
                "unmatched_mean_interv_DOR": float(unmatched_vals.mean()) if len(unmatched_vals) else math.nan,
            }
        ]
    )


def select_event_terms(event_model: pd.DataFrame, preferred: str) -> pd.DataFrame:
    subset = event_model[event_model["model"] == preferred].copy()
    if preferred.startswith("event_logistic_mixed_vb"):
        subset = subset[subset["covariance"] == "vb_posterior"]
    else:
        subset = subset[subset["covariance"] == "max_edge_downstream_basin_or_year_cluster"]
    return subset


def decide(event_model: pd.DataFrame, preferred: str) -> tuple[str, dict[str, float]]:
    subset = select_event_terms(event_model, preferred)
    primary = subset[subset["term"] == "log1p_interv_DOR"]
    secondary = subset[subset["term"] == "log1p_interv_DOR:up_severity_log_z"]
    details: dict[str, float] = {}
    primary_negative = False
    secondary_positive = False
    if not primary.empty:
        row = primary.iloc[0]
        details.update(
            {
                "primary_coef": float(row["coef"]),
                "primary_ci_lower": float(row["ci_lower"]),
                "primary_ci_upper": float(row["ci_upper"]),
            }
        )
        primary_negative = row["coef"] < 0.0 and row["ci_upper"] < 0.0
    if not secondary.empty:
        row = secondary.iloc[0]
        details.update(
            {
                "interaction_coef": float(row["coef"]),
                "interaction_ci_lower": float(row["ci_lower"]),
                "interaction_ci_upper": float(row["ci_upper"]),
            }
        )
        secondary_positive = row["coef"] > 0.0 and row["ci_lower"] > 0.0

    if primary_negative:
        return "weak_but_real", details
    if secondary_positive:
        return "conditional", details
    return "clean_null", details


def write_figure(edge_model: pd.DataFrame, event_model: pd.DataFrame, event: pd.DataFrame, preferred: str) -> None:
    OUT_FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), constrained_layout=True)

    ax = axes[0, 0]
    matched = np.log1p(
        pd.to_numeric(event.loc[event["matched_int"] == 1, "interv_DOR"], errors="coerce").dropna()
    )
    unmatched = np.log1p(
        pd.to_numeric(event.loc[event["matched_int"] == 0, "interv_DOR"], errors="coerce").dropna()
    )
    box = ax.boxplot(
        [matched, unmatched],
        tick_labels=["Matched", "Unmatched"],
        showfliers=False,
        patch_artist=True,
        widths=0.55,
    )
    for patch, color in zip(box["boxes"], ["#3b7697", "#b65b38"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
    ax.set_ylabel("log1p(intervening DOR)")
    ax.set_title("A. Event-weighted DOR (descriptive only)")

    ax = axes[0, 1]
    edge_terms = edge_model[
        (edge_model["covariance"] == "max_downstream_or_basin_cluster")
        & (~edge_model["term"].isin(["const", "Intercept"]))
    ].copy()
    edge_terms = edge_terms.sort_values("coef")
    y = np.arange(len(edge_terms))
    ax.errorbar(
        edge_terms["coef"],
        y,
        xerr=[
            edge_terms["coef"] - edge_terms["ci_lower"],
            edge_terms["ci_upper"] - edge_terms["coef"],
        ],
        fmt="o",
        color="#2f5d62",
        ecolor="#777777",
        capsize=3,
    )
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_yticks(y, [pretty_term(t) for t in edge_terms["term"]], fontsize=8)
    ax.set_xlabel("Log-odds coefficient")
    ax.set_title("B. Edge matched-fraction model")

    ax = axes[1, 0]
    event_terms = select_event_terms(event_model, preferred)
    show_terms = [
        "log1p_interv_DOR",
        "log1p_interv_DOR:up_severity_log_z",
        "up_severity_log_z",
        "up_duration_log_z",
        "upstream_flash_flag",
        "enso_suppressing",
    ]
    event_terms = event_terms[event_terms["term"].isin(show_terms)].copy()
    event_terms["order"] = event_terms["term"].map({term: idx for idx, term in enumerate(show_terms)})
    event_terms = event_terms.sort_values("order", ascending=False)
    y = np.arange(len(event_terms))
    ax.errorbar(
        event_terms["coef"],
        y,
        xerr=[
            event_terms["coef"] - event_terms["ci_lower"],
            event_terms["ci_upper"] - event_terms["coef"],
        ],
        fmt="o",
        color="#6f5d95",
        ecolor="#777777",
        capsize=3,
    )
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_yticks(y, [pretty_term(t) for t in event_terms["term"]], fontsize=8)
    ax.set_xlabel("Log-odds coefficient")
    ax.set_title("C. Event-level storage decision terms")

    ax = axes[1, 1]
    heat = event[["interv_DOR", "up_severity_log", "matched_int"]].dropna().copy()
    heat["dor_bin"] = pd.qcut(heat["interv_DOR"], q=3, labels=False, duplicates="drop")
    heat["severity_bin"] = pd.qcut(heat["up_severity_log"], q=3, labels=False, duplicates="drop")
    pivot = heat.pivot_table(
        values="matched_int", index="severity_bin", columns="dor_bin", aggfunc="mean", observed=False
    )
    image = ax.imshow(pivot.to_numpy(dtype=float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)), [f"DOR {int(c) + 1}" for c in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)), [f"Severity {int(i) + 1}" for i in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white", fontsize=8)
    ax.set_xlabel("Intervening DOR tercile")
    ax.set_ylabel("Upstream severity tercile")
    ax.set_title("D. Matched fraction by regulation and severity")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Matched fraction")

    fig.suptitle("CAMELS-IND intervening-storage tests for drought coherence", fontsize=14, fontweight="bold")
    fig.savefig(OUT_FIG_PNG, dpi=300)
    fig.savefig(OUT_FIG_SVG)


def pretty_term(term: str) -> str:
    return {
        "log1p_interv_DOR": "Intervening DOR",
        "log1p_interv_DOR:up_severity_log_z": "DOR x severity",
        "up_severity_log_z": "Upstream severity",
        "up_duration_log_z": "Upstream duration",
        "upstream_flash_flag": "Flash flag",
        "enso_suppressing": "ENSO suppressing",
        "log_area_ratio": "Area ratio",
        "aridity_d_z": "Downstream aridity",
        "bfi_d_z": "Downstream BFI",
        "log_path_proxy_z": "Spacing proxy",
    }.get(term, term)


def write_qa(
    edge: pd.DataFrame,
    event: pd.DataFrame,
    edge_model: pd.DataFrame,
    vif: pd.DataFrame,
    event_model: pd.DataFrame,
    unmatched: pd.DataFrame,
    mono: pd.DataFrame,
    edge_model_n: int,
    event_model_n: int,
    preferred: str,
    decision: str,
    details: dict[str, float],
) -> None:
    edge_primary = edge_model[
        (edge_model["covariance"] == "max_downstream_or_basin_cluster")
        & (edge_model["term"] == "log1p_interv_DOR")
    ]
    edge_line = "not available"
    if not edge_primary.empty:
        row = edge_primary.iloc[0]
        edge_line = (
            f"coef {row['coef']:.4f}, CI [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}], "
            f"p {row['p_value']:.4g}"
        )
    primary_line = "primary term not available"
    primary_or_line = "primary odds ratio not available"
    if {"primary_coef", "primary_ci_lower", "primary_ci_upper"} <= set(details):
        primary_line = (
            f"coef {details['primary_coef']:.4f}, CI "
            f"[{details['primary_ci_lower']:.4f}, {details['primary_ci_upper']:.4f}]"
        )
        primary_or_line = (
            f"OR {math.exp(details['primary_coef']):.3f}, OR interval "
            f"[{math.exp(details['primary_ci_lower']):.3f}, {math.exp(details['primary_ci_upper']):.3f}]"
        )
    interaction_line = "interaction term not available"
    if {"interaction_coef", "interaction_ci_lower", "interaction_ci_upper"} <= set(details):
        interaction_line = (
            f"coef {details['interaction_coef']:.4f}, CI "
            f"[{details['interaction_ci_lower']:.4f}, {details['interaction_ci_upper']:.4f}]"
        )
    test = unmatched.iloc[0]

    lines = [
        "# CAMELS-IND Intervening-Storage Human Tests QA Note",
        "",
        "Date built: 2026-06-03",
        "",
        "Tasks: C10.1-C10.5.",
        "",
        "## Registered Decision",
        "",
        "Primary hypothesis: storage added between an upstream and downstream gauge suppresses nested-event coherence, strongest for less severe droughts.",
        "",
        f"Decision: `{decision}`.",
        f"Preferred event model: `{preferred}`.",
        f"Primary event term `log1p_interv_DOR`: {primary_line}.",
        f"Primary event odds-ratio scale: {primary_or_line}.",
        f"Secondary interaction `log1p_interv_DOR:up_severity_log_z`: {interaction_line}.",
        "",
        "## Inputs And Covariate QA",
        "",
        f"Direct nested edges in storage table: {len(edge)}.",
        f"Event-edge opportunities in event table: {len(event)}.",
        f"Finite edge-model rows: {edge_model_n}.",
        f"Finite event-model rows: {event_model_n}.",
        f"Edges with downstream total storage lower than upstream total storage: {int(edge['storage_decrease_flag'].sum())}.",
        f"Edges with downstream dam count lower than upstream dam count: {int(edge['dam_count_decrease_flag'].sum())}.",
        "",
        "Attribute monotonicity check:",
    ]
    for row in mono.itertuples(index=False):
        lines.append(
            f"- `{row.attribute}`: valid {row.valid_edges}, downstream<upstream {row.downstream_lt_upstream}, "
            f"equal {row.equal_edges}, median downstream-upstream {row.median_downstream_minus_upstream:.6g}."
        )
    lines.extend(
        [
            "",
            "## Edge-Level Binomial Model",
            "",
            "Response: matched versus unmatched upstream event-edge opportunities.",
            "Fixed predictors: log1p(intervening DOR), log(area ratio), downstream aridity, downstream BFI, and log spacing proxy.",
            f"Intervening-DOR edge coefficient with wider downstream/basin clustered SE: {edge_line}.",
            "",
            "VIF:",
        ]
    )
    for row in vif.itertuples(index=False):
        lines.append(f"- `{row.term}`: {row.vif:.3f}.")
    lines.extend(
        [
            "",
            "## Event-Level Descriptive Companion",
            "",
            f"Matched median intervening DOR: {test.matched_median_interv_DOR:.6g}; unmatched median intervening DOR: {test.unmatched_median_interv_DOR:.6g}.",
            "This comparison is event-weighted and descriptive only. No Mann-Whitney p-value is reported because intervening DOR is constant within each edge, so event opportunities are not independent draws for this covariate; the edge-level GLM and mixed event model are the inferential tests.",
            "",
            "## Outputs",
            "",
            "- `data/processed/camels_ind_intervening_storage_edges_q80.csv`",
            "- `data/processed/camels_ind_intervening_storage_event_table_q80.csv`",
            "- `data/processed/camels_ind_intervening_storage_edge_glm_q80.csv`",
            "- `data/processed/camels_ind_intervening_storage_vif_q80.csv`",
            "- `data/processed/camels_ind_intervening_storage_event_model_q80.csv`",
            "- `data/processed/camels_ind_intervening_storage_unmatched_test_q80.csv`",
            "- `figures/figure_camels_ind_intervening_storage_tests_q80.png`",
            "- `figures/figure_camels_ind_intervening_storage_tests_q80.svg`",
            "",
            "## Interpretation Rule",
            "",
            "Do not revive the old downstream-reservoir-index claim unless this sharper intervening-storage test supports it. If the registered decision is `clean_null`, report human modification as weak/null in the first Q80 build even if some unadjusted correlations have suggestive signs.",
            "",
        ]
    )
    QA_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    edge, mono = build_edge_table()
    event = build_event_table(edge)

    OUT_EDGE_TABLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_EVENT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    edge.to_csv(OUT_EDGE_TABLE, index=False)
    event.to_csv(OUT_EVENT_TABLE, index=False)

    edge_model, vif, edge_model_df = fit_edge_model(edge)
    event_model, event_model_df, preferred = fit_event_model(event)
    unmatched = descriptive_unmatched_test(event)
    decision, details = decide(event_model, preferred)

    edge_model.to_csv(OUT_EDGE_MODEL, index=False)
    vif.to_csv(OUT_VIF, index=False)
    event_model.to_csv(OUT_EVENT_MODEL, index=False)
    unmatched.to_csv(OUT_UNMATCHED, index=False)
    write_figure(edge_model, event_model, event, preferred)
    write_qa(
        edge,
        event,
        edge_model,
        vif,
        event_model,
        unmatched,
        mono,
        len(edge_model_df),
        len(event_model_df),
        preferred,
        decision,
        details,
    )

    print(f"edges={len(edge)} event_opportunities={len(event)}")
    print(f"preferred_event_model={preferred} decision={decision}")
    if details:
        print(details)
    print(f"wrote {OUT_EDGE_TABLE}")
    print(f"wrote {OUT_EVENT_MODEL}")
    print(f"wrote {OUT_FIG_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
