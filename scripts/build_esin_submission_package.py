#!/usr/bin/env python3
"""Build the ESIN SDG 13 submission package for the CAMELS-IND manuscript."""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "submission" / "esin_sdg13_camels_ind_2026-06-03"
ZIP_PATH = ROOT / "submission" / "esin_sdg13_camels_ind_2026-06-03.zip"

MAIN_DRAFT = ROOT / "manuscript" / "camels_ind_esin_sdg13_draft.md"
SI_MAP = ROOT / "manuscript" / "camels_ind_si_sensitivity_map.md"
CLAIM_OUTLINE = ROOT / "manuscript" / "camels_ind_claim_to_evidence_outline.md"

PANDOC = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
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
    "figures/figure_camels_ind_event_results_q80.png": "02_figures/Figure_1_event_coherence_ENSO_q80.png",
    "figures/figure_camels_ind_event_results_q80.svg": "02_figures/Figure_1_event_coherence_ENSO_q80.svg",
    "figures/figure_camels_ind_intervening_storage_tests_q80.png": "02_figures/Figure_2_storage_hypothesis_q80.png",
    "figures/figure_camels_ind_intervening_storage_tests_q80.svg": "02_figures/Figure_2_storage_hypothesis_q80.svg",
    "figures/figure_camels_ind_pivot_results.png": "02_figures/Figure_S1_daily_pivot_validation.png",
    "figures/figure_camels_ind_pivot_results.svg": "02_figures/Figure_S1_daily_pivot_validation.svg",
}

SUPPLEMENT_TABLES = [
    "data/processed/camels_ind_sensitivity_summary.csv",
    "data/processed/camels_ind_climate_mixed_model_q70.csv",
    "data/processed/camels_ind_climate_mixed_model_q80.csv",
    "data/processed/camels_ind_climate_mixed_model_q90.csv",
    "data/processed/camels_ind_climate_mixed_model_q80_lag90.csv",
    "data/processed/camels_ind_climate_mixed_model_q80_lag120.csv",
    "data/processed/camels_ind_climate_leave_one_year_out_q70.csv",
    "data/processed/camels_ind_climate_leave_one_year_out_q80.csv",
    "data/processed/camels_ind_climate_leave_one_year_out_q90.csv",
    "data/processed/camels_ind_climate_leave_one_year_out_q80_lag90.csv",
    "data/processed/camels_ind_climate_leave_one_year_out_q80_lag120.csv",
    "data/processed/camels_ind_enso_dmi_interaction_q80_year_level.csv",
    "data/processed/camels_ind_enso_dmi_interaction_q80_tests.csv",
    "data/processed/camels_ind_enso_dmi_interaction_q80_mixed_model.csv",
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
    "data/manifests/camels_ind_placeholder_hallucination_audit.md",
    "data/manifests/data_manifest.csv",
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
    shutil.copy2(src, dst)


def md_table_from_csv(path: Path, columns: list[str], rename: dict[str, str] | None = None) -> str:
    if rename is None:
        rename = {}
    df = pd.read_csv(path)
    df = df[columns].copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    df = df.rename(columns=rename)
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def references() -> str:
    return """
## References

Chuphal, D. S., and Mishra, V. (2025). Increased drought synchronicity in Indian rivers under anthropogenic warming. AGU Advances, 6(5), e2025AV001850. https://doi.org/10.1029/2025AV001850

International Research Institute for Climate and Society. (2026). ENSO Quick Look. Columbia Climate School. https://iri.columbia.edu/our-expertise/climate/forecasts/enso/current/ Accessed 2026-06-03.

Jha, V. B., Gujrati, A., and Singh, R. P. (2022). Complex network theoretic assessment of precipitation-driven meteorological drought in India: past and future. International Journal of Climatology, 42(6), 3274-3289. https://doi.org/10.1002/joc.7397

Konapala, G., and Mishra, A. (2017). Review of complex networks application in hydroclimatic extremes with an implementation to characterize spatio-temporal drought propagation in continental USA. Journal of Hydrology, 555, 600-620. https://doi.org/10.1016/j.jhydrol.2017.10.033

Konapala, G., Mondal, S., and Mishra, A. (2022). Quantifying spatial drought propagation potential in North America using complex network theory. Water Resources Research, 58(3), e2021WR030914. https://doi.org/10.1029/2021WR030914

Kurths, J., Agarwal, A., Shukla, R., Marwan, N., Rathinasamy, M., Caesar, L., Krishnan, R., and Merz, B. (2019). Unravelling the spatial diversity of Indian precipitation teleconnections via a non-linear multi-scale approach. Nonlinear Processes in Geophysics, 26, 251-266. https://doi.org/10.5194/npg-26-251-2019

Liu, L., Gao, C., Zhu, Z., Zhang, S., and Tang, X. (2024). Investigating the spatial propagation patterns of meteorological drought events and underlying mechanisms using complex network theory: a case study of the Yangtze River Basin, China. Climate Dynamics, 62(8), 8035-8055. https://doi.org/10.1007/s00382-024-07322-y

Mangukiya, N. K., Kumar, K. B., Dey, P., Sharma, S., Bejagam, V., Mujumdar, P. P., and Sharma, A. (2025). CAMELS-IND: hydrometeorological time series and catchment attributes for 228 catchments in Peninsular India. Earth System Science Data, 17, 461-491. https://doi.org/10.5194/essd-17-461-2025

Muthuvel, D., and Sivakumar, B. (2024). Cascading spatial drought network: a complex networks approach to track propagation of meteorological droughts to agricultural droughts. Journal of Environmental Management, 370, 122511. https://doi.org/10.1016/j.jenvman.2024.122511

NOAA Climate Prediction Center. (2026). Oceanic Nino Index data. https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt Accessed 2026-06-03.

NOAA Physical Sciences Laboratory. (2026). Dipole Mode Index HadISST monthly data. https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data Accessed 2026-06-03.

Singh, R., and Mishra, V. (2024a). Enhanced modulation of streamflow flash droughts by reservoir operations in India. Water Resources Research, 60(6). https://doi.org/10.1029/2024WR037036

Singh, R., and Mishra, V. (2024b). Atmospheric and land drivers of streamflow flash droughts in India. Journal of Geophysical Research: Atmospheres, 129(4). https://doi.org/10.1029/2023JD040257

Tijdeman, E., Hannaford, J., and Stahl, K. (2018). Human influences on streamflow drought characteristics in England and Wales. Hydrology and Earth System Sciences, 22, 1051-1064. https://doi.org/10.5194/hess-22-1051-2018

Van Loon, A. F. (2015). Hydrological drought explained. WIREs Water, 2, 359-392. https://doi.org/10.1002/wat2.1085

Van Loon, A. F., Gleeson, T., Clark, J., Van Dijk, A. I. J. M., Stahl, K., Hannaford, J., et al. (2016). Drought in the Anthropocene. Nature Geoscience, 9, 89-91. https://doi.org/10.1038/ngeo2646
"""


def declarations() -> str:
    return """
## Statements And Declarations

Funding: To be completed by the corresponding author before submission. No funding statement has been invented in this package.

Competing interests: To be completed by the corresponding author before submission.

Ethics approval and consent to participate: Not applicable for this analysis of published hydrometeorological data; confirm during submission.

Consent for publication: Not applicable for this analysis of published hydrometeorological data; confirm during submission.

Data availability: Primary source data are CAMELS-IND v2.2 from Zenodo record 10.5281/zenodo.14999580, CPC ONI from the NOAA Climate Prediction Center, and DMI from NOAA PSL HadISST. Compact processed result tables and QA manifests are included in this submission package under `03_supplement/tables` and `05_reproducibility`.

Code availability: Reproducibility scripts are included under `05_reproducibility/scripts`. A public repository URL or DOI should be inserted before journal upload if required by the final data/code policy.

Author contributions: To be completed by the corresponding author before submission.
"""


def figure_captions() -> str:
    return """
## Figure Captions

Figure 1. Daily CAMELS-IND drought-event coherence and ENSO conditioning across direct nested catchment edges. Panels summarize the Q80 event inventory, matched and buffered upstream event-edge opportunities, onset-lag behavior for matched events, and year-level matched fractions under the first-pass ENSO-only suppressing monsoon screen.

Figure 2. Intervening-storage hypothesis test for direct nested CAMELS-IND edges. Panels summarize descriptive storage distributions and review-corrected model estimates. The pre-registered static storage-buffering hypothesis is not supported after accounting for climate state, event severity, duration, edge, downstream gauge, and monsoon year.

Supplementary Figure S1. Daily pivot validation and monthly-branch context. The daily nested-event formulation provides non-saturated event-level coherence metrics, while the preliminary monthly branch is retained as methodological support rather than as the manuscript estimand.
"""


def manuscript() -> str:
    draft = MAIN_DRAFT.read_text(encoding="utf-8")
    body = draft.split("## Figure Plan")[0].strip()
    lines = [line for line in body.splitlines() if not line.startswith("Status:")]
    body = "\n".join(lines)
    body = body.replace(
        "Keywords: streamflow drought; ENSO; CAMELS-IND; drought synchrony; nested catchments; SDG 13; climate action; early warning",
        "Keywords: streamflow drought; ENSO; CAMELS-IND; drought synchrony; nested catchments; climate action",
    )
    body = body.replace(
        "# ENSO-Conditioned Streamflow Drought Coherence Across Nested Indian Catchments",
        "# ENSO-Conditioned Streamflow Drought Coherence Across Nested Indian Catchments\n\n"
        "Article type: Research Article\n\n"
        "Target collection: Sustainable Development Goal 13: Climate Action, Earth Science Informatics\n\n"
        "Author information: To be completed by the corresponding author before journal upload. "
        "This package intentionally does not invent author names, affiliations, ORCID IDs, email addresses, funding, or contribution statements.",
    )
    return "\n\n".join([body, declarations().strip(), references().strip(), figure_captions().strip()])


def cover_letter() -> str:
    return """
# Cover Letter Template

Dear Editors,

We submit the manuscript "ENSO-Conditioned Streamflow Drought Coherence Across Nested Indian Catchments" for consideration as a Research Article in Earth Science Informatics and for the Springer Nature collection "Sustainable Development Goal 13: Climate Action."

The manuscript develops a reproducible daily streamflow drought-event framework using CAMELS-IND v2.2 and physically nested Indian catchments. It shows that ENSO-suppressing monsoon years robustly increase nested drought-event coherence, while a pre-registered static intervening-storage buffering hypothesis is not supported after grouped-dependence corrections. The contribution is aligned with SDG 13 because it links climate-state information to observed hydrological drought coherence, early-warning context, and adaptive water-risk assessment.

The paper is not under consideration elsewhere. All author details, funding statements, competing-interest statements, and author-contribution text should be completed and confirmed by the corresponding author before upload.

Please consider this manuscript for the Sustainable Development Goal 13: Climate Action collection.

Sincerely,

[Corresponding author name, affiliation, postal address, email, and ORCID to be completed]
"""


def checklist() -> str:
    return """
# ESIN Pre-Upload Checklist

- [ ] Insert final author names, affiliations, ORCID IDs, corresponding-author email, and postal address.
- [ ] Complete Funding, Competing interests, and Author contributions statements.
- [ ] Confirm whether the article type should be Research Article in the Springer submission system.
- [ ] Upload `01_main_manuscript/ESIN_SDG13_CAMELS_IND_main_manuscript.docx`.
- [ ] Upload separate figure files from `02_figures`.
- [ ] Upload `03_supplement/ESM_1_sensitivity_and_reproducibility.docx` or its Markdown/PDF equivalent.
- [ ] Upload `04_cover_letter/cover_letter_ESIN_SDG13.docx`.
- [ ] Confirm final public code/data repository URL or DOI if the journal form asks for one.
- [ ] Run a final Word/PDF visual check on a machine with LibreOffice or Microsoft Word.
- [ ] Confirm that the only remaining `To be completed` text is author-controlled metadata.
"""


def readme() -> str:
    return """
# ESIN SDG 13 CAMELS-IND Submission Package

Package date: 2026-06-03

Target journal: Earth Science Informatics

Target collection: Sustainable Development Goal 13: Climate Action

This package contains the journal-facing manuscript files, separate figure assets, supplementary sensitivity tables, cover-letter template, reproducibility scripts, compact processed result tables, and QA/provenance notes for the CAMELS-IND drought-coherence manuscript.

The package intentionally excludes the large raw CAMELS-IND archive and full intermediate state grids. The source DOI, hashes, scripts, compact results, and QA manifests are included so the analysis chain remains traceable without turning the submission ZIP into a raw-data dump.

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
- Abstract target is 150-250 words.
- Keywords target is 4-6 keywords.
- Required declaration areas include Funding, Competing interests, Ethics/Consent when applicable, Data availability, Code/material availability, and Authors' contributions.
- Figures should be provided with clear legends/captions. Panel labels should use lower-case letters when panels are present.
- Research data policy is Type 3: data availability statements are expected and repository deposition is strongly encouraged.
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

Excluded large products:

- Raw CAMELS-IND ZIP archive.
- Full daily drought-state and threshold-state grids.
- Full Q70/Q90 event-match tables beyond the compact summary/model tables.

Regeneration:

Run the scripts in `05_reproducibility/scripts` from the repository root in the order documented by `docs/reproduction.md` and the QA manifests. The package can be rebuilt with `scripts/build_esin_submission_package.py`.
"""


def supplement() -> str:
    sensitivity_table = md_table_from_csv(
        ROOT / "data/processed/camels_ind_sensitivity_summary.csv",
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
    dmi_table = md_table_from_csv(
        ROOT / "data/processed/camels_ind_enso_dmi_interaction_q80_mixed_model.csv",
        [
            "subset",
            "term",
            "coef",
            "ci_lower",
            "ci_upper",
            "odds_ratio",
            "or_ci_lower",
            "or_ci_upper",
        ],
        {
            "subset": "Subset",
            "term": "Term",
            "coef": "Coef",
            "ci_lower": "CI lower",
            "ci_upper": "CI upper",
            "odds_ratio": "OR",
            "or_ci_lower": "OR lower",
            "or_ci_upper": "OR upper",
        },
    )
    return f"""
# Electronic Supplementary Material 1

## Sensitivity And Reproducibility Tables

This supplement records the robustness checks supporting the CAMELS-IND ESIN SDG 13 manuscript.

## S1 Threshold And Matching-Window Sensitivity

{sensitivity_table}

Interpretation: Q70, Q80, Q90, Q80 lag90, and Q80 lag120 all retain a positive ENSO coherence association. The mixed-model odds ratios range from 1.79 to 2.22, and leave-one-year-out year-level differences remain positive in every listed variant.

## S2 ENSO x DMI Offset Sensitivity

{dmi_table}

Interpretation: the El Nino x high-DMI term is negative in both all-event and monsoon-start models, consistent with positive-IOD/high-DMI offset behavior. The first-pass manuscript screen therefore remains ENSO-only, with DMI routed to sensitivity.

## S3 Strict Flash Sensitivity

The broad legacy flash screen classified 5,421 of 6,123 Q80 drought events and is retained only as a legacy diagnostic. The active strict flash flag identifies 479 events. Strict-flash upstream event-edge opportunities have lower matched fraction than non-strict-flash opportunities, 0.485 versus 0.572, so flash behavior is retained as sensitivity context rather than a headline mechanism.

## S4 Files

Supplementary tables are provided in `03_supplement/tables`. Reproducibility scripts, QA manifests, and compact primary outputs are provided in `05_reproducibility`.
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
- Final public code/data repository URL or DOI if required by the submission system.

Suggested technical statements already drafted in the manuscript:

- Ethics approval and consent: Not applicable for analysis of published hydrometeorological data; confirm during submission.
- Data availability: CAMELS-IND v2.2 from Zenodo DOI 10.5281/zenodo.14999580; CPC ONI; NOAA PSL DMI; compact processed results and scripts included in this package/repository.
- Code availability: scripts included in `05_reproducibility/scripts`; final public repository URL or DOI to be supplied if required.
"""


def run_pandoc(src: Path, dst: Path) -> str:
    pandoc_path = Path(PANDOC)
    if not pandoc_path.exists():
        return f"Pandoc not found; skipped {dst.name}."
    try:
        subprocess.run([str(pandoc_path), str(src), "-o", str(dst)], check=True)
    except Exception as exc:  # pragma: no cover
        return f"Pandoc failed for {dst.name}: {exc}"
    return f"Created {dst.name} with pandoc."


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
    except Exception as exc:  # pragma: no cover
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
        rows.append(
            {
                "relative_path": rel.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    out = PACKAGE / "qa" / "package_manifest.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["relative_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)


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


def qa_report(docx_notes: list[str]) -> str:
    return "\n".join(
        [
            "# Package QA Report",
            "",
            "Date built: 2026-06-03",
            "",
            "## Build Results",
            "",
            *[f"- {note}" for note in docx_notes],
            f"- Package manifest: `qa/package_manifest.csv`.",
            f"- ZIP archive: `{ZIP_PATH.name}`.",
            "",
            "## Scope Check",
            "",
            "- Main manuscript generated from `manuscript/camels_ind_esin_sdg13_draft.md`.",
            "- Q70/Q90 and Q80 lag90/lag120 sensitivity outputs included.",
            "- ENSO x DMI offset-interaction sensitivity included.",
            "- Large raw and intermediate data products excluded by design.",
            "- Author metadata placeholders remain intentionally unresolved.",
            "",
            "## Known Pre-Upload Requirement",
            "",
            "Run final visual QA in Microsoft Word or LibreOffice before journal upload if this machine still lacks `soffice`.",
        ]
    )


def main() -> int:
    for rel in DIRS:
        (PACKAGE / rel).mkdir(parents=True, exist_ok=True)

    # Journal-facing documents.
    main_md = PACKAGE / "01_main_manuscript" / "ESIN_SDG13_CAMELS_IND_main_manuscript.md"
    cover_md = PACKAGE / "04_cover_letter" / "cover_letter_ESIN_SDG13.md"
    esm_md = PACKAGE / "03_supplement" / "ESM_1_sensitivity_and_reproducibility.md"
    write(main_md, manuscript())
    write(PACKAGE / "01_main_manuscript" / "ESIN_SDG13_CAMELS_IND_declarations_TO_COMPLETE.md", declarations_doc())
    write(cover_md, cover_letter())
    write(esm_md, supplement())
    write(PACKAGE / "README_SUBMISSION_PACKAGE.md", readme())
    write(PACKAGE / "00_PRE_UPLOAD_CHECKLIST.md", checklist())
    write(PACKAGE / "05_reproducibility" / "reproducibility_manifest.md", reproducibility_manifest())
    write(PACKAGE / "06_guidelines" / "esin_guideline_notes.md", guideline_notes())

    # Supporting manuscript notes.
    copy_file("manuscript/camels_ind_claim_to_evidence_outline.md", "05_reproducibility/manifests/camels_ind_claim_to_evidence_outline.md")
    copy_file("manuscript/camels_ind_si_sensitivity_map.md", "05_reproducibility/manifests/camels_ind_si_sensitivity_map.md")

    # Figures, tables, QA manifests, and scripts.
    for src, dst in FIGURES.items():
        copy_file(src, dst)
    for src in SUPPLEMENT_TABLES:
        copy_file(src, f"03_supplement/tables/{Path(src).name}")
    for src in REPRO_TABLES:
        copy_file(src, f"05_reproducibility/tables/{Path(src).name}")
    for src in MANIFESTS:
        copy_file(src, f"05_reproducibility/manifests/{Path(src).name}")
    for script in sorted((ROOT / "scripts").glob("*.py")):
        if script.name.startswith("._"):
            continue
        copy_file(f"scripts/{script.name}", f"05_reproducibility/scripts/{script.name}")

    docx_notes = []
    main_docx = main_md.with_suffix(".docx")
    cover_docx = cover_md.with_suffix(".docx")
    esm_docx = esm_md.with_suffix(".docx")
    for src, dst in [(main_md, main_docx), (cover_md, cover_docx), (esm_md, esm_docx)]:
        docx_notes.append(run_pandoc(src, dst))
    for docx in [main_docx, cover_docx, esm_docx]:
        if docx.exists():
            docx_notes.append(render_check(docx))

    write(PACKAGE / "qa" / "package_qa_report.md", qa_report(docx_notes))
    package_manifest()
    zip_package()

    print(f"Built package: {PACKAGE}")
    print(f"Built zip: {ZIP_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
