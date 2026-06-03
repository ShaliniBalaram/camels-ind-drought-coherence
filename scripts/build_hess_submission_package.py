#!/usr/bin/env python3
"""Build a HESS-target submission package for the CAMELS-IND manuscript."""

from __future__ import annotations

import csv
import hashlib
import shutil
import subprocess
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "submission" / "hess_camels_ind_2026-06-03"
ZIP_PATH = ROOT / "submission" / "hess_camels_ind_2026-06-03.zip"
HESS_DRAFT = ROOT / "manuscript" / "camels_ind_hess_draft.md"
PANDOC = shutil.which("pandoc") or "/opt/homebrew/bin/pandoc"
PDF_ENGINE = shutil.which("xelatex") or shutil.which("pdflatex")


DIRS = [
    "01_manuscript",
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
    "figures/figure_camels_ind_study_area_network.png": "02_figures/Figure_1_study_area_nested_network.png",
    "figures/figure_camels_ind_study_area_network.svg": "02_figures/Figure_1_study_area_nested_network.svg",
    "figures/figure_camels_ind_event_results_q80.png": "02_figures/Figure_2_event_coherence_ENSO_q80.png",
    "figures/figure_camels_ind_event_results_q80.svg": "02_figures/Figure_2_event_coherence_ENSO_q80.svg",
    "figures/figure_camels_ind_intervening_storage_tests_q80.png": "02_figures/Figure_3_storage_hypothesis_q80.png",
    "figures/figure_camels_ind_intervening_storage_tests_q80.svg": "02_figures/Figure_3_storage_hypothesis_q80.svg",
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
    "data/manifests/camels_ind_enso_loyo_prediction_q80_qa.md",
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


def remove_status_and_notes(text: str) -> str:
    body = text.split("## Figure Plan")[0].strip()
    lines = [line for line in body.splitlines() if not line.startswith("Status:")]
    return "\n".join(lines).strip()


def references_from_draft(text: str) -> str:
    if "## Reference Notes" not in text:
        return "## References\n\n"
    notes = text.split("## Reference Notes", 1)[1].strip()
    return "## References\n\n" + notes


def availability_and_declarations() -> str:
    return """
## Code and data availability

Primary data are CAMELS-IND v2.2 from Zenodo DOI 10.5281/zenodo.14999580, CPC ONI from the NOAA Climate Prediction Center, and DMI from NOAA PSL HadISST. Compact processed result tables, QA manifests, and scripts are included in this package under `03_supplement` and `05_reproducibility`. A final public repository URL or DOI should be inserted before submission if the authors deposit the code and derived tables separately.

## Author contributions

To be completed by the corresponding author before submission.

## Competing interests

To be completed by the corresponding author before submission.

## Acknowledgements

To be completed by the corresponding author before submission.
"""


def figure_captions_and_embeds() -> str:
    return """
## Figures

![Study area and direct nested network. CAMELS-IND Q80 event gauges and direct physically nested upstream-downstream edges used for daily event matching. Grey outlines show CAMELS-IND catchments in the streamflow-sufficient archive; red points show the 218 gauges with retained Q80 drought events; blue line segments show the 185 direct nested edges.](../02_figures/Figure_1_study_area_nested_network.png)

![Daily CAMELS-IND drought-event coherence and ENSO conditioning across direct nested catchment edges. Panels summarize the Q80 event inventory, matched and buffered upstream event-edge opportunities, onset-lag behavior for matched events, strict-flash diagnostics, year-level matched fractions under the ENSO-only suppressing monsoon screen, and weak human-attribute rank correlations.](../02_figures/Figure_2_event_coherence_ENSO_q80.png)

![Intervening-storage hypothesis test for direct nested CAMELS-IND edges. Panels summarize descriptive storage distributions and review-corrected model estimates. The pre-registered static storage-buffering hypothesis is not supported after accounting for climate state, event severity, duration, edge, upstream gauge, downstream gauge, and monsoon year.](../02_figures/Figure_3_storage_hypothesis_q80.png)
"""


def manuscript() -> str:
    draft = HESS_DRAFT.read_text(encoding="utf-8")
    body = remove_status_and_notes(draft)
    refs = references_from_draft(draft)
    body = body.replace(
        "# ENSO-Conditioned Streamflow Drought Coherence Across Nested Indian Catchments",
        "# ENSO-Conditioned Streamflow Drought Coherence Across Nested Indian Catchments\n\n"
        "Target journal: Hydrology and Earth System Sciences\n\n"
        "Author information: To be completed by the corresponding author before journal upload. "
        "This package intentionally does not invent author names, affiliations, ORCID IDs, email addresses, funding, or contribution statements.",
    )
    return "\n\n".join([body, availability_and_declarations().strip(), refs.strip(), figure_captions_and_embeds().strip()])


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


def supplement() -> str:
    sens = md_table(
        ROOT / "data" / "processed" / "camels_ind_sensitivity_summary.csv",
        ["variant", "description", "overall_matched_fraction", "enso_mixed_or", "enso_mixed_or_ci_lower", "enso_mixed_or_ci_upper", "loyo_all_positive"],
        {
            "variant": "Variant",
            "description": "Description",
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
    return f"""
# Supplementary Material

## S1 Threshold And Matching-Window Sensitivity

{sens}

## S2 ENSO x DMI Offset Sensitivity

{dmi}

## S3 Leave-One-Year-Out ENSO Prediction Diagnostic

{pred}

## S4 Reproducibility Files

Machine-readable CSV tables are included in `03_supplement/tables`. Scripts, QA manifests, and compact primary outputs are included in `05_reproducibility`.
"""


def cover_letter() -> str:
    return """
# Cover Letter Template

Dear Hydrology and Earth System Sciences Editors,

We submit the manuscript "ENSO-Conditioned Streamflow Drought Coherence Across Nested Indian Catchments" for consideration as a research article in Hydrology and Earth System Sciences.

The manuscript develops a reproducible daily streamflow drought-event matching workflow for physically nested CAMELS-IND catchments. It shows that ENSO-suppressing monsoon years robustly increase nested drought-event coherence, while a pre-registered static intervening-storage buffering hypothesis is not supported after grouped-dependence and crossed-node corrections. The contribution is hydrological: it distinguishes near-synchronous climate-conditioned drought coherence from routed propagation and local buffering in observed regulated streamflow records.

The manuscript is not under consideration elsewhere. All author names, affiliations, funding statements, competing-interest statements, and contribution text should be completed and confirmed by the corresponding author before upload.

Sincerely,

[Corresponding author name, affiliation, postal address, email, and ORCID to be completed]
"""


def checklist() -> str:
    return """
# HESS Pre-Upload Checklist

- [ ] Insert final author names, affiliations, ORCID IDs, corresponding-author email, and postal address.
- [ ] Complete author contributions, competing interests, acknowledgements, and any funding statement.
- [ ] Upload `01_manuscript/HESS_CAMELS_IND_main_manuscript_line_numbered.pdf`.
- [ ] Keep `01_manuscript/HESS_CAMELS_IND_main_manuscript.docx` as a fallback editable file.
- [ ] Upload separate figure files from `02_figures` if requested.
- [ ] Upload `03_supplement/HESS_CAMELS_IND_supplement.pdf` or Markdown equivalent.
- [ ] Insert final public code/data repository DOI or URL in the Code and data availability section.
- [ ] Run a final visual check in a PDF viewer and, if using DOCX, in Microsoft Word or LibreOffice.
"""


def guideline_notes() -> str:
    return """
# HESS Guideline Notes

Checked: 2026-06-03

Working target: Hydrology and Earth System Sciences.

Useful official pages:

- https://www.hydrology-and-earth-system-sciences.net/for_authors/manuscript_preparation.html
- https://www.hydrology-and-earth-system-sciences.net/submission.html
- https://www.hydrology-and-earth-system-sciences.net/for_authors/data_policy.html

Package-relevant points:

- Initial submissions should provide a review-ready manuscript PDF.
- Line numbers and page numbers are expected for review.
- Data and code availability must be stated clearly.
- Figures should be readable and supplied separately when requested.
- Author-controlled metadata has not been invented in this package.
"""


def readme() -> str:
    return """
# HESS CAMELS-IND Submission Package

Package date: 2026-06-03

Target journal: Hydrology and Earth System Sciences

This package is the hydrology-first version prepared for Hydrology and Earth System Sciences. It includes a line-numbered manuscript PDF, DOCX fallback, separate figures, supplementary sensitivity tables, reproducibility scripts, QA manifests, and a cover-letter template.

The package excludes the large raw CAMELS-IND archive and full intermediate daily grids. Source DOI, compact results, scripts, and QA notes are included.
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


def run_pandoc_md_to_pdf(src: Path, dst: Path, header: Path) -> str:
    if not PDF_ENGINE:
        return f"PDF build skipped for {dst.name}: no LaTeX engine found."
    try:
        subprocess.run(
            [
                PANDOC,
                str(src.name),
                "-o",
                str(dst),
                "--pdf-engine",
                PDF_ENGINE,
                "--resource-path",
                ".:../02_figures",
                "--include-in-header",
                str(header),
                "-V",
                "geometry:margin=1in",
            ],
            cwd=src.parent,
            check=True,
        )
    except Exception as exc:
        return f"PDF build failed for {dst.name}: {exc}"
    return f"Created {dst.name}."


def manifest() -> None:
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
    for script in sorted((ROOT / "scripts").glob("*.py")):
        if not script.name.startswith("._") and script.name != "build_esin_submission_package.py":
            copy_file(f"scripts/{script.name}", f"05_reproducibility/scripts/{script.name}")

    main_md = PACKAGE / "01_manuscript" / "HESS_CAMELS_IND_main_manuscript.md"
    supp_md = PACKAGE / "03_supplement" / "HESS_CAMELS_IND_supplement.md"
    cover_md = PACKAGE / "04_cover_letter" / "cover_letter_HESS.md"
    write(main_md, manuscript())
    write(supp_md, supplement())
    write(cover_md, cover_letter())
    write(PACKAGE / "00_PRE_UPLOAD_CHECKLIST.md", checklist())
    write(PACKAGE / "README_SUBMISSION_PACKAGE.md", readme())
    write(PACKAGE / "06_guidelines" / "hess_guideline_notes.md", guideline_notes())
    write(
        PACKAGE / "qa" / "lineno_header.tex",
        "\\usepackage{lineno}\n\\linenumbers\n\\usepackage{setspace}\n\\doublespacing",
    )

    notes = []
    notes.append(run_pandoc_md_to_docx(main_md, PACKAGE / "01_manuscript" / "HESS_CAMELS_IND_main_manuscript.docx"))
    notes.append(run_pandoc_md_to_pdf(main_md, PACKAGE / "01_manuscript" / "HESS_CAMELS_IND_main_manuscript_line_numbered.pdf", PACKAGE / "qa" / "lineno_header.tex"))
    notes.append(run_pandoc_md_to_docx(supp_md, PACKAGE / "03_supplement" / "HESS_CAMELS_IND_supplement.docx"))
    notes.append(run_pandoc_md_to_pdf(supp_md, PACKAGE / "03_supplement" / "HESS_CAMELS_IND_supplement.pdf", PACKAGE / "qa" / "lineno_header.tex"))
    notes.append(run_pandoc_md_to_docx(cover_md, PACKAGE / "04_cover_letter" / "cover_letter_HESS.docx"))

    write(
        PACKAGE / "qa" / "package_qa_report.md",
        "\n".join(
            [
                "# HESS Package QA Report",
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
                "- HESS-target hydrology framing used.",
                "- Short 15-day and 30-day matching-window sensitivities included.",
                "- Study-area/network map included as Figure 1.",
                "- Crossed-node random-effects outputs included.",
                "- Author-controlled metadata remains intentionally unresolved.",
            ]
        ),
    )
    manifest()
    zip_package()
    print(f"Built package: {PACKAGE}")
    print(f"Built zip: {ZIP_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
