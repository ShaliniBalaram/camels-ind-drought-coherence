#!/usr/bin/env python3
"""Build the ESIN SDG 13 reframed CAMELS-IND submission package."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "submission" / "esin_sdg13_camels_ind_reframed_2026-06-03"
ZIP_PATH = ROOT / "submission" / "esin_sdg13_camels_ind_reframed_2026-06-03.zip"
MAIN_DRAFT = ROOT / "manuscript" / "camels_ind_esin_sdg13_reframed.md"
SI_MAP = ROOT / "manuscript" / "camels_ind_si_sensitivity_map.md"
CLAIM_OUTLINE = ROOT / "manuscript" / "camels_ind_claim_to_evidence_outline.md"

PANDOC = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
PDF_ENGINE = shutil.which("xelatex") or shutil.which("pdflatex")
RENDER_DOCX = Path(os.environ.get("RENDER_DOCX", "render_docx.py"))


DIRS = [
    "01_main_manuscript",
    "02_figures",
    "03_supplement/tables",
    "04_cover_letter",
    "05_reproducibility/manifests",
    "05_reproducibility/scripts",
    "05_reproducibility/tables",
    "06_guidelines",
    "qa",
]

FIGURES = {
    "figures/figure_camels_ind_pipeline_workflow.png": "02_figures/Figure_1_reproducible_event_network_workflow.png",
    "figures/figure_camels_ind_pipeline_workflow.svg": "02_figures/Figure_1_reproducible_event_network_workflow.svg",
    "figures/figure_camels_ind_study_area_network.png": "02_figures/Figure_2_study_area_nested_network.png",
    "figures/figure_camels_ind_study_area_network.svg": "02_figures/Figure_2_study_area_nested_network.svg",
    "figures/figure_camels_ind_event_results_q80.png": "02_figures/Figure_3_event_coherence_ENSO_q80.png",
    "figures/figure_camels_ind_event_results_q80.svg": "02_figures/Figure_3_event_coherence_ENSO_q80.svg",
    "figures/figure_camels_ind_intervening_storage_tests_q80.png": "02_figures/Figure_4_storage_hypothesis_q80.png",
    "figures/figure_camels_ind_intervening_storage_tests_q80.svg": "02_figures/Figure_4_storage_hypothesis_q80.svg",
    "figures/figure_camels_ind_pivot_results.png": "02_figures/Figure_S1_daily_pivot_validation.png",
    "figures/figure_camels_ind_pivot_results.svg": "02_figures/Figure_S1_daily_pivot_validation.svg",
}

SUPPLEMENT_TABLES = [
    "data/processed/camels_ind_sensitivity_summary.csv",
    "data/processed/camels_ind_enso_dmi_interaction_q80_mixed_model.csv",
    "data/processed/camels_ind_enso_dmi_interaction_q80_tests.csv",
    "data/processed/camels_ind_enso_loyo_prediction_summary_q80.csv",
    "data/processed/camels_ind_enso_loyo_prediction_q80.csv",
    "data/processed/camels_ind_climate_mixed_model_q70.csv",
    "data/processed/camels_ind_climate_mixed_model_q80.csv",
    "data/processed/camels_ind_climate_mixed_model_q90.csv",
    "data/processed/camels_ind_climate_mixed_model_q80_lag15.csv",
    "data/processed/camels_ind_climate_mixed_model_q80_lag30.csv",
    "data/processed/camels_ind_climate_mixed_model_q80_lag90.csv",
    "data/processed/camels_ind_climate_mixed_model_q80_lag120.csv",
    "data/processed/camels_ind_revision_lag_tail_summary_q80.csv",
    "data/processed/camels_ind_revision_match_method_counts_q80.csv",
    "data/processed/camels_ind_revision_lag_tail_edge_correlations_q80.csv",
    "data/processed/camels_ind_revision_low_dor_enso_sensitivity_q80.csv",
    "data/processed/camels_ind_revision_decade_trend_q80.csv",
    "data/processed/camels_ind_revision_edge_catalogue_q80.csv",
]

REPRO_TABLES = [
    "data/processed/camels_ind_domain_inventory.csv",
    "data/processed/camels_ind_direct_nested_edges.csv",
    "data/processed/camels_ind_threshold_events_q80.csv",
    "data/processed/camels_ind_event_matches_q80.csv",
    "data/processed/camels_ind_event_edge_metrics_q80.csv",
    "data/processed/camels_ind_monsoon_climate_years.csv",
    "data/processed/camels_ind_climate_year_level_tests_q80.csv",
    "data/processed/camels_ind_climate_leave_one_year_out_q80.csv",
    "data/processed/camels_ind_climate_mixed_model_q80.csv",
    "data/processed/camels_ind_intervening_storage_edges_q80.csv",
    "data/processed/camels_ind_intervening_storage_event_model_q80.csv",
    "data/processed/camels_ind_intervening_storage_edge_glm_q80.csv",
    "data/processed/camels_ind_intervening_storage_vif_q80.csv",
    "data/processed/camels_ind_intervening_storage_unmatched_test_q80.csv",
    "data/processed/camels_ind_revision_lag_tail_summary_q80.csv",
    "data/processed/camels_ind_revision_match_method_counts_q80.csv",
    "data/processed/camels_ind_revision_lag_tail_edge_correlations_q80.csv",
    "data/processed/camels_ind_revision_low_dor_enso_sensitivity_q80.csv",
    "data/processed/camels_ind_revision_decade_trend_q80.csv",
    "data/processed/camels_ind_revision_edge_catalogue_q80.csv",
]

MANIFESTS = [
    "data/manifests/camels_ind_source_note.md",
    "data/manifests/camels_ind_schema_qa.md",
    "data/manifests/camels_ind_nested_pair_qa.md",
    "data/manifests/camels_ind_threshold_events_q80_qa.md",
    "data/manifests/camels_ind_event_matching_q80_qa.md",
    "data/manifests/camels_ind_climate_conditioning_q80_qa.md",
    "data/manifests/camels_ind_intervening_storage_human_tests_q80_qa.md",
    "data/manifests/camels_ind_sensitivity_qa.md",
    "data/manifests/camels_ind_enso_dmi_interaction_q80_qa.md",
    "data/manifests/camels_ind_enso_loyo_prediction_q80_qa.md",
    "data/manifests/camels_ind_esin_revision_diagnostics_q80_qa.md",
    "data/manifests/camels_ind_placeholder_hallucination_audit.md",
    "data/manifests/data_manifest.csv",
]

ACTIVE_SCRIPTS = [
    "scripts/download_data.py",
    "scripts/download_climate_indices.py",
    "scripts/build_camels_ind_domain_inventory.py",
    "scripts/build_camels_ind_nested_pairs.py",
    "scripts/build_camels_ind_threshold_events.py",
    "scripts/match_camels_ind_threshold_events.py",
    "scripts/analyze_camels_ind_climate_conditioning.py",
    "scripts/analyze_camels_ind_intervening_storage.py",
    "scripts/analyze_camels_ind_enso_dmi_interaction.py",
    "scripts/analyze_camels_ind_enso_out_of_sample.py",
    "scripts/analyze_esin_revision_diagnostics.py",
    "scripts/summarize_camels_ind_sensitivities.py",
    "scripts/build_camels_ind_pipeline_schematic.py",
    "scripts/build_camels_ind_study_area_map.py",
    "scripts/build_camels_ind_event_figures.py",
    "scripts/build_camels_ind_figures.py",
    "scripts/build_esin_reframed_submission_package.py",
]


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(src_rel: str, dst_rel: str) -> None:
    src = ROOT / src_rel
    dst = PACKAGE / dst_rel
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def md_table(path: Path, columns: list[str], rename: dict[str, str]) -> str:
    df = pd.read_csv(path)[columns].copy().rename(columns=rename)
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")
    return "\n".join(lines)


def storage_model_table(path: Path) -> str:
    df = pd.read_csv(path)[["model", "term", "coef", "ci_lower", "ci_upper"]].copy()
    df["odds_ratio"] = df["coef"].map(math.exp)
    df["or_ci_lower"] = df["ci_lower"].map(math.exp)
    df["or_ci_upper"] = df["ci_upper"].map(math.exp)
    df = df.rename(
        columns={
            "model": "Model",
            "term": "Term",
            "coef": "Coef",
            "ci_lower": "Coef CI lower",
            "ci_upper": "Coef CI upper",
            "odds_ratio": "OR",
            "or_ci_lower": "OR lower",
            "or_ci_upper": "OR upper",
        }
    )
    for col in ["Coef", "Coef CI lower", "Coef CI upper", "OR", "OR lower", "OR upper"]:
        df[col] = df[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")
    return "\n".join(lines)


def body_without_notes(text: str) -> str:
    body = text.split("## Figure Plan", 1)[0].strip()
    lines = [line for line in body.splitlines() if not line.startswith("Status:")]
    return "\n".join(lines).strip()


def references_from_draft(text: str) -> str:
    if "## Reference Notes" not in text:
        return "## References\n\n"
    notes = text.split("## Reference Notes", 1)[1].strip()
    return "## References\n\n" + notes


def declarations() -> str:
    return """
## Statements And Declarations

Funding: To be completed by the corresponding author before submission. No funding statement has been invented in this package.

Competing interests: To be completed by the corresponding author before submission.

Ethics approval and consent to participate: Not applicable for this analysis of published hydrometeorological data; confirm during submission.

Consent for publication: Not applicable for this analysis of published hydrometeorological data; confirm during submission.

Data availability: Primary source data are CAMELS-IND v2.2 from Zenodo record 10.5281/zenodo.14999580, CPC ONI from the NOAA Climate Prediction Center, and DMI from NOAA PSL HadISST. Compact processed result tables and QA manifests are included in this submission package under `03_supplement/tables` and `05_reproducibility`.

Code availability: Reproducibility scripts are included under `05_reproducibility/scripts`. A public repository URL or DOI for the exact reproducibility bundle should be inserted before resubmission.

Author contributions: To be completed by the corresponding author before submission.
"""


def figure_captions_and_embeds() -> str:
    return """
## Figures

![Reproducible event-network workflow for climate-conditioned drought coherence. The staged pipeline converts CAMELS-IND observed daily streamflow into gauge-specific thresholds, drought events, a geometry-based directed nested-edge network, upstream-downstream event matches, and a climate-conditioned inference layer. QA and provenance run through the full pipeline.](../02_figures/Figure_1_reproducible_event_network_workflow.png)

![Study area and direct nested network. CAMELS-IND Q80 event gauges and direct physically nested upstream-downstream edges used for daily event matching. Grey outlines show CAMELS-IND catchments in the streamflow-sufficient archive; red points show the 218 gauges with retained Q80 drought events; blue line segments show the 185 direct nested edges.](../02_figures/Figure_2_study_area_nested_network.png)

![Daily CAMELS-IND drought-event coherence and ENSO conditioning across direct nested catchment edges. Panels summarize the Q80 event inventory, matched and unmatched upstream event-edge opportunities, onset-lag behavior for matched events, strict-flash diagnostics, year-level matched fractions under the ENSO-only suppressing monsoon screen, and weak human-attribute rank correlations.](../02_figures/Figure_3_event_coherence_ENSO_q80.png)

![Intervening-storage hypothesis test for direct nested CAMELS-IND edges. Panels summarize descriptive storage distributions and review-corrected model estimates. The pre-registered static storage-attribute hypothesis is not supported after accounting for climate state, event severity, duration, edge, upstream gauge, downstream gauge, and monsoon year; this is not a test of dynamic reservoir operations.](../02_figures/Figure_4_storage_hypothesis_q80.png)
"""


def manuscript() -> str:
    draft = MAIN_DRAFT.read_text(encoding="utf-8")
    body = body_without_notes(draft)
    refs = references_from_draft(draft)
    body = body.replace(
        "# Detecting climate-conditioned drought coherence in large-sample streamflow archives: a reproducible event-network workflow demonstrated on CAMELS-IND",
        "# Detecting climate-conditioned drought coherence in large-sample streamflow archives: a reproducible event-network workflow demonstrated on CAMELS-IND\n\n"
        "Article type: Research Article\n\n"
        "Target journal: Earth Science Informatics\n\n"
        "Target collection: Sustainable Development Goal 13: Climate Action\n\n"
        "Author information: To be completed by the corresponding author before journal upload. "
        "This package intentionally does not invent author names, affiliations, ORCID IDs, email addresses, funding, or contribution statements.",
    )
    return "\n\n".join([body, declarations().strip(), refs.strip(), figure_captions_and_embeds().strip()])


def supplement() -> str:
    sensitivity = md_table(
        ROOT / "data" / "processed" / "camels_ind_sensitivity_summary.csv",
        [
            "variant",
            "description",
            "event_count",
            "overall_matched_fraction",
            "enso_mixed_or",
            "enso_mixed_or_ci_lower",
            "enso_mixed_or_ci_upper",
            "loyo_all_positive",
        ],
        {
            "variant": "Variant",
            "description": "Description",
            "event_count": "Events",
            "overall_matched_fraction": "Matched fraction",
            "enso_mixed_or": "ENSO OR",
            "enso_mixed_or_ci_lower": "OR lower",
            "enso_mixed_or_ci_upper": "OR upper",
            "loyo_all_positive": "LOYO positive",
        },
    )
    dmi = md_table(
        ROOT / "data" / "processed" / "camels_ind_enso_dmi_interaction_q80_mixed_model.csv",
        ["subset", "term", "odds_ratio", "or_ci_lower", "or_ci_upper"],
        {
            "subset": "Subset",
            "term": "Term",
            "odds_ratio": "OR",
            "or_ci_lower": "OR lower",
            "or_ci_upper": "OR upper",
        },
    )
    pred = md_table(
        ROOT / "data" / "processed" / "camels_ind_enso_loyo_prediction_summary_q80.csv",
        ["subset", "enso_group_mean_mae", "baseline_mean_mae", "enso_group_mean_rmse", "baseline_mean_rmse"],
        {
            "subset": "Subset",
            "enso_group_mean_mae": "ENSO MAE",
            "baseline_mean_mae": "Baseline MAE",
            "enso_group_mean_rmse": "ENSO RMSE",
            "baseline_mean_rmse": "Baseline RMSE",
        },
    )
    storage = storage_model_table(
        ROOT / "data" / "processed" / "camels_ind_intervening_storage_event_model_q80.csv"
    )
    lag_tail = md_table(
        ROOT / "data" / "processed" / "camels_ind_revision_lag_tail_summary_q80.csv",
        [
            "matched_events_with_lag",
            "mean_lag_days",
            "sd_lag_days",
            "median_lag_days",
            "q25_lag_days",
            "q75_lag_days",
            "q95_lag_days",
            "n_lag_gt20_days",
            "fraction_lag_gt20_days",
            "n_lag_20_to_40_days",
            "fraction_lag_20_to_40_days",
        ],
        {
            "matched_events_with_lag": "Matched events",
            "mean_lag_days": "Mean lag",
            "sd_lag_days": "SD lag",
            "median_lag_days": "Median lag",
            "q25_lag_days": "Q25 lag",
            "q75_lag_days": "Q75 lag",
            "q95_lag_days": "Q95 lag",
            "n_lag_gt20_days": "N lag >20d",
            "fraction_lag_gt20_days": "Frac lag >20d",
            "n_lag_20_to_40_days": "N lag 20-40d",
            "fraction_lag_20_to_40_days": "Frac lag 20-40d",
        },
    )
    match_methods = md_table(
        ROOT / "data" / "processed" / "camels_ind_revision_match_method_counts_q80.csv",
        ["match_method", "event_edge_opportunities", "fraction"],
        {
            "match_method": "Match method",
            "event_edge_opportunities": "Opportunities",
            "fraction": "Fraction",
        },
    )
    lag_corr = md_table(
        ROOT / "data" / "processed" / "camels_ind_revision_lag_tail_edge_correlations_q80.csv",
        ["predictor", "n_edges", "spearman_rho", "pearson_r"],
        {
            "predictor": "Predictor",
            "n_edges": "Edges",
            "spearman_rho": "Spearman rho",
            "pearson_r": "Pearson r",
        },
    )
    low_dor = md_table(
        ROOT / "data" / "processed" / "camels_ind_revision_low_dor_enso_sensitivity_q80.csv",
        ["subset", "climate_group", "event_edge_opportunities", "matched_event_edges", "matched_fraction"],
        {
            "subset": "Subset",
            "climate_group": "Climate group",
            "event_edge_opportunities": "Opportunities",
            "matched_event_edges": "Matched",
            "matched_fraction": "Matched fraction or difference",
        },
    )
    decade = md_table(
        ROOT / "data" / "processed" / "camels_ind_revision_decade_trend_q80.csv",
        [
            "decade",
            "years",
            "event_edge_opportunities",
            "matched_event_edges",
            "mean_annual_matched_fraction",
            "annual_linear_slope_per_decade",
        ],
        {
            "decade": "Decade",
            "years": "Years",
            "event_edge_opportunities": "Opportunities",
            "matched_event_edges": "Matched",
            "mean_annual_matched_fraction": "Mean annual matched fraction",
            "annual_linear_slope_per_decade": "Annual slope per decade",
        },
    )
    return f"""
# Electronic Supplementary Material 1

## Sensitivity And Reproducibility Tables

This supplement records robustness checks and compact model outputs for the ESIN SDG 13 reframed manuscript.

## S1 Threshold And Matching-Window Sensitivity

{sensitivity}

Interpretation: Q70, Q80, Q90, and Q80 lag15/lag30/lag90/lag120 all retain a positive ENSO coherence association. Mixed-model odds ratios range from 1.79 to 2.22, and leave-one-year-out year-level differences remain positive in every listed variant.

## S2 ENSO x DMI Offset Sensitivity

{dmi}

Interpretation: the El Nino x high-DMI term is negative in both all-event and monsoon-start models, consistent with positive-IOD/high-DMI offset behavior. The first-pass manuscript screen therefore remains ENSO-only, with DMI routed to sensitivity.

## S3 Leave-One-Year-Out ENSO Prediction Diagnostic

{pred}

Interpretation: ENSO conditioning modestly reduces held-out annual error relative to an unconditional annual mean. This supports retrospective climate-conditioning context, not operational forecast skill.

## S4 Intervening Storage Event Model

{storage}

Interpretation: the primary intervening-DOR term is null on both coefficient and odds-ratio scales (OR 0.999, OR interval 0.868 to 1.148), while the storage-severity interaction is opposite the registered buffering mechanism. The OR values in this table are computed by exponentiating the current `camels_ind_intervening_storage_event_model_q80.csv` coefficient-scale output, so the supplement, main manuscript, and reproducibility manifest all trace to the same model result. The manuscript therefore reports non-support for the pre-registered static storage-attribute hypothesis, not a refutation of dynamic reservoir operations.

## S5 Major-Revision Diagnostics

### S5.1 Matched-Lag Tail

{lag_tail}

### S5.2 Match-Method Counts

{match_methods}

### S5.3 Lag-Tail Edge Correlations

{lag_corr}

Interpretation: the lagged tail is real but not strongly explained by the available static edge attributes. These are screening correlations, not causal tests.

### S5.4 Low-DOR ENSO Sensitivity

{low_dor}

Interpretation: ENSO-suppressing years retain higher matched fractions in lower-DOR subsets, so the ENSO association is not confined to highly regulated edges. This does not create a naturalized-flow counterfactual.

### S5.5 Decadal Matched-Fraction Summary

{decade}

Interpretation: annual matched fraction does not show an obvious monotonic increase through 1980-2020. The simple annual slope is descriptive and does not rule out non-stationarity in operations, climate, or observation networks.

## S6 Edge Catalogue And Reproducibility Files

The full 185-edge catalogue is included as `03_supplement/tables/camels_ind_revision_edge_catalogue_q80.csv`, with edge IDs, upstream/downstream gauges, basins, area ratio, spacing proxy, intervening DOR, storage, dams, matched fraction, unmatched fraction, and median onset lag.

Machine-readable CSV tables are included in `03_supplement/tables`. Scripts, QA manifests, and compact primary outputs are included in `05_reproducibility`.
"""


def cover_letter() -> str:
    return """
# Cover Letter Template

Dear Editors,

We submit the manuscript "Detecting climate-conditioned drought coherence in large-sample streamflow archives: a reproducible event-network workflow demonstrated on CAMELS-IND" for consideration as a Research Article in Earth Science Informatics and for the Springer Nature collection "Sustainable Development Goal 13: Climate Action."

The manuscript contributes a reproducible computational workflow for extracting drought-coherence diagnostics from large-sample streamflow archives. The workflow converts daily observed CAMELS-IND streamflow into a directed nested-catchment drought-event network, includes QA and provenance checks at each stage, and applies year-level summaries, sensitivity subsets, and crossed random-effects checks to avoid pseudoreplication in networked event data. The India demonstration shows substantial but non-saturated coherence, predominantly near-synchronous matched events with a lagged tail, higher coherence in ENSO-suppressing monsoon years, and non-support for a pre-registered static storage-attribute hypothesis after grouped-dependence correction.

The manuscript is aligned with SDG 13 because it converts observed hydrological records into reproducible drought-monitoring diagnostics that could complement existing meteorological, agricultural, and water-resources monitoring. It is framed as a scripted retrospective workflow and diagnostic layer, not as an alert product, validated forecast, naturalized attribution product, or standalone released tool.

The manuscript is not under consideration elsewhere. All author names, affiliations, funding statements, competing-interest statements, and contribution text should be completed and confirmed by the corresponding author before upload.

Please consider this manuscript for the Sustainable Development Goal 13: Climate Action collection.

Sincerely,

[Corresponding author name, affiliation, postal address, email, and ORCID to be completed]
"""


def checklist() -> str:
    return """
# ESIN Reframed Pre-Upload Checklist

- [ ] Insert final author names, affiliations, ORCID IDs, corresponding-author email, and postal address.
- [ ] Complete Funding, Competing interests, and Author contributions statements.
- [ ] Confirm whether the article type should be Research Article in the Springer submission system.
- [ ] Upload `01_main_manuscript/ESIN_SDG13_CAMELS_IND_reframed_main_manuscript.docx`.
- [ ] Upload separate figure files from `02_figures`.
- [ ] Upload `03_supplement/ESM_1_reframed_sensitivity_and_reproducibility.docx` or the Markdown/PDF equivalent.
- [ ] Upload `04_cover_letter/cover_letter_ESIN_SDG13_reframed.docx`.
- [ ] Deposit the scripts, compact processed tables, manifests, and package metadata in a public repository or Zenodo record, then insert the final URL/DOI in the manuscript and submission system.
- [ ] Run a final Word/PDF visual check on a machine with LibreOffice or Microsoft Word.
- [ ] Confirm that the only remaining `To be completed` text is author-controlled metadata.
"""


def readme() -> str:
    return """
# ESIN SDG 13 CAMELS-IND Reframed Submission Package

Package date: 2026-06-03

Target journal: Earth Science Informatics

Target collection: Sustainable Development Goal 13: Climate Action

This package is the workflow-first ESIN reframing of the CAMELS-IND drought-coherence manuscript, revised toward a bounded drought-monitoring diagnostic rather than an operational forecast or naturalized attribution product. It contains the journal-facing manuscript files, separate figure assets, supplementary sensitivity and major-revision diagnostic tables, cover-letter template, reproducibility scripts, compact processed result tables, and QA/provenance notes.

The package intentionally excludes the large raw CAMELS-IND archive and full intermediate daily grids. The source DOI, scripts, compact results, and QA manifests are included so the analysis chain remains traceable without turning the submission ZIP into a raw-data dump. A public repository or Zenodo DOI should be created before resubmission so reviewers can access the exact reproducibility bundle outside the manuscript-upload system.

Important: author names, affiliations, ORCID IDs, funding, competing interests, and contribution statements are not invented here. Complete those fields before upload.
"""


def guideline_notes() -> str:
    return """
# ESIN Guideline Notes

Checked: 2026-06-03

Sources:

- Earth Science Informatics submission guidelines: https://link.springer.com/journal/12145/submission-guidelines
- Springer Nature collection page: https://link.springer.com/collections/dahehjcaed
- Springer Nature research data policy: https://www.springernature.com/gp/authors/research-data-policy

Package-relevant requirements captured here:

- The collection title is "Sustainable Development Goal 13: Climate Action" and the participating journal is Earth Science Informatics.
- The collection page recommends noting the special collection in the cover letter.
- ESIN asks for a title page with title, author details, corresponding author, and ORCID where available.
- Abstract target is 150-250 words; the current major-revision abstract is still technical and may need final trimming if the submission system enforces this strictly.
- Keywords target is often 4-6 keywords; the reframed manuscript keeps the requested informatics signals and can be trimmed during upload if the system enforces a maximum.
- Required declaration areas include Funding, Competing interests, Ethics/Consent when applicable, Data availability, Code/material availability, and Authors' contributions.
- Research data policy is Type 3: data availability statements are expected and repository deposition is strongly encouraged. For this revision, repository deposition is a scientific need because reproducibility is part of the core claim.
"""


def reproducibility_manifest() -> str:
    return """
# Reproducibility Manifest

Primary data products:

- CAMELS-IND v2.2 streamflow-sufficient archive, Zenodo DOI 10.5281/zenodo.14999580.
- CPC ONI ASCII index, pinned locally through `scripts/download_climate_indices.py`.
- NOAA PSL HadISST DMI index, pinned locally through `scripts/download_climate_indices.py`.

Included compact outputs:

- Direct nested edge table.
- Q80 drought-event inventory and Q80 upstream-downstream event matches.
- ENSO year-level tests, leave-one-year-out checks, and mixed model outputs.
- Intervening-storage event and model outputs.
- Q70/Q90 and matching-window sensitivity summary.
- ENSO x DMI interaction sensitivity outputs.
- Major-revision diagnostics: lag-tail summaries, match-method counts, low-DOR ENSO sensitivity, decadal matched-fraction summary, lag-tail edge correlations, and the 185-edge catalogue.

Excluded large products:

- Raw CAMELS-IND ZIP archive.
- Full daily drought-state and threshold-state grids.
- Full Q70/Q90 event-match tables beyond compact summary/model tables.
- Naturalized-flow counterfactuals, stakeholder validation, and operational forecast outputs.

Regeneration:

Run the scripts in `05_reproducibility/scripts` from the repository root in the order documented by `docs/reproduction.md` and the QA manifests. The major-revision diagnostics are created with `scripts/analyze_esin_revision_diagnostics.py`. The package can be rebuilt with `scripts/build_esin_reframed_submission_package.py`.
"""


def declarations_doc() -> str:
    return """
# Declarations To Complete Before ESIN Upload

This file exists to prevent accidental invention of author-controlled metadata.

Required before upload:

- Funding statement.
- Competing interests statement.
- Author contributions statement.
- Final corresponding-author name, affiliation, email, postal address, and ORCID.
- Final public code/data repository URL or DOI for the exact reproducibility bundle.

Suggested technical statements already drafted in the manuscript:

- Ethics approval and consent: Not applicable for analysis of published hydrometeorological data; confirm during submission.
- Data availability: CAMELS-IND v2.2 from Zenodo DOI 10.5281/zenodo.14999580; CPC ONI; NOAA PSL DMI; compact processed results and scripts included in this package/repository.
- Code availability: scripts included in `05_reproducibility/scripts`; final public repository URL or DOI to be supplied before resubmission.
"""


def run_pandoc_md_to_docx(src: Path, dst: Path) -> str:
    try:
        subprocess.run(
            [
                PANDOC,
                str(src.name),
                "-o",
                str(dst),
                "--resource-path",
                ".:../02_figures",
            ],
            cwd=src.parent,
            check=True,
        )
    except Exception as exc:
        return f"DOCX build failed for {dst.name}: {exc}"
    return f"Created {dst.name}."


def run_pandoc_md_to_pdf(src: Path, dst: Path) -> str:
    if not PDF_ENGINE:
        return f"PDF build skipped for {dst.name}: no LaTeX engine found."
    cmd = [
        PANDOC,
        str(src.name),
        "-o",
        str(dst),
        "--pdf-engine",
        PDF_ENGINE,
        "--resource-path",
        ".:../02_figures",
        "-V",
        "geometry:margin=1in",
    ]
    header = PACKAGE / "qa" / "pandoc_pdf_header.tex"
    if header.exists():
        cmd.extend(["--include-in-header", str(header)])
    try:
        subprocess.run(cmd, cwd=src.parent, check=True)
    except Exception as exc:
        return f"PDF build failed for {dst.name}: {exc}"
    return f"Created {dst.name}."


def render_check(docx: Path) -> str:
    soffice = shutil.which("soffice")
    if not soffice:
        return f"Visual DOCX render QA skipped for {docx.name}: LibreOffice/soffice not found."
    if not RENDER_DOCX.exists():
        return f"Visual DOCX render QA skipped for {docx.name}: render_docx.py not found."
    out_dir = PACKAGE / "qa" / f"{docx.stem}_render"
    try:
        subprocess.run(
            ["python3", str(RENDER_DOCX), str(docx), "--output_dir", str(out_dir)],
            check=True,
        )
    except Exception as exc:
        return f"Visual DOCX render QA failed for {docx.name}: {exc}"
    return f"Visual DOCX render QA created in {out_dir.relative_to(PACKAGE)}."


def package_manifest() -> None:
    rows = []
    for path in sorted(PACKAGE.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(PACKAGE)
        if any(part.startswith("._") for part in rel.parts) or path.name == ".DS_Store":
            continue
        rows.append({"relative_path": rel.as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)})
    out = PACKAGE / "qa" / "package_manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


def cleanup_appledouble_files() -> None:
    for path in PACKAGE.rglob("._*"):
        if path.is_file():
            path.unlink()


def zip_package() -> None:
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(PACKAGE.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PACKAGE)
            if any(part.startswith("._") for part in rel.parts) or path.name == ".DS_Store":
                continue
            archive.write(path, arcname=f"{PACKAGE.name}/{rel.as_posix()}")


def qa_report(notes: list[str]) -> str:
    return "\n".join(
        [
            "# ESIN Reframed Package QA Report",
            "",
            "Date built: 2026-06-03",
            "",
            "## Build Results",
            "",
            *[f"- {note}" for note in notes],
            "- Package manifest: `qa/package_manifest.csv`.",
            f"- ZIP archive: `{ZIP_PATH.name}`.",
            "",
            "## Scope Check",
            "",
            "- Main manuscript generated from `manuscript/camels_ind_esin_sdg13_reframed.md`.",
            "- Workflow-first title, abstract, contributions paragraph, Methods staging sentence, and transferable methodology discussion are included.",
            "- Figure 1 is the reproducible event-network workflow schematic.",
            "- Wording is limited to reproducible workflow/scripted pipeline/diagnostic layer, not a standalone released tool, operational forecast, or naturalized attribution product.",
            "- Q70/Q90, Q80 lag15/lag30/lag90/lag120, ENSO x DMI, and ENSO leave-one-year-out prediction outputs are included.",
            "- Author metadata placeholders remain intentionally unresolved.",
            "",
            "## Known Pre-Upload Requirement",
            "",
            "Run final visual QA in Microsoft Word or LibreOffice before journal upload if this machine still lacks `soffice`.",
        ]
    )


def main() -> int:
    if PACKAGE.exists():
        shutil.rmtree(PACKAGE)
    for rel in DIRS:
        (PACKAGE / rel).mkdir(parents=True, exist_ok=True)

    for src, dst in FIGURES.items():
        copy_file(src, dst)
    for src in SUPPLEMENT_TABLES:
        copy_file(src, f"03_supplement/tables/{Path(src).name}")
    for src in REPRO_TABLES:
        copy_file(src, f"05_reproducibility/tables/{Path(src).name}")
    for src in MANIFESTS:
        copy_file(src, f"05_reproducibility/manifests/{Path(src).name}")
    for src in ACTIVE_SCRIPTS:
        copy_file(src, f"05_reproducibility/scripts/{Path(src).name}")
    copy_file(str(SI_MAP.relative_to(ROOT)), "05_reproducibility/manifests/camels_ind_si_sensitivity_map.md")
    copy_file(str(CLAIM_OUTLINE.relative_to(ROOT)), "05_reproducibility/manifests/camels_ind_claim_to_evidence_outline.md")

    main_md = PACKAGE / "01_main_manuscript" / "ESIN_SDG13_CAMELS_IND_reframed_main_manuscript.md"
    supp_md = PACKAGE / "03_supplement" / "ESM_1_reframed_sensitivity_and_reproducibility.md"
    cover_md = PACKAGE / "04_cover_letter" / "cover_letter_ESIN_SDG13_reframed.md"
    write(main_md, manuscript())
    write(supp_md, supplement())
    write(cover_md, cover_letter())
    write(PACKAGE / "01_main_manuscript" / "ESIN_SDG13_CAMELS_IND_declarations_TO_COMPLETE.md", declarations_doc())
    write(PACKAGE / "00_PRE_UPLOAD_CHECKLIST.md", checklist())
    write(PACKAGE / "README_SUBMISSION_PACKAGE.md", readme())
    write(PACKAGE / "05_reproducibility" / "reproducibility_manifest.md", reproducibility_manifest())
    write(PACKAGE / "06_guidelines" / "esin_guideline_notes.md", guideline_notes())
    write(
        PACKAGE / "qa" / "pandoc_pdf_header.tex",
        "\\usepackage{ragged2e}\n\\AtBeginDocument{\\RaggedRight}",
    )

    notes = []
    main_docx = main_md.with_suffix(".docx")
    supp_docx = supp_md.with_suffix(".docx")
    cover_docx = cover_md.with_suffix(".docx")
    notes.append(run_pandoc_md_to_docx(main_md, main_docx))
    notes.append(run_pandoc_md_to_pdf(main_md, main_md.with_suffix(".pdf")))
    notes.append(run_pandoc_md_to_docx(supp_md, supp_docx))
    notes.append(run_pandoc_md_to_pdf(supp_md, supp_md.with_suffix(".pdf")))
    notes.append(run_pandoc_md_to_docx(cover_md, cover_docx))

    for docx in [main_docx, supp_docx, cover_docx]:
        if docx.exists():
            notes.append(render_check(docx))

    write(PACKAGE / "qa" / "package_qa_report.md", qa_report(notes))
    cleanup_appledouble_files()
    package_manifest()
    cleanup_appledouble_files()
    zip_package()
    print(f"Built package: {PACKAGE}")
    print(f"Built zip: {ZIP_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
