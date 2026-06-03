# CAMELS IND drought coherence workflow

This repository contains a reproducible Python workflow for studying drought event coherence across nested CAMELS IND catchments.

The workflow builds daily low flow drought events from observed streamflow, constructs physically nested upstream and downstream catchment pairs, matches upstream events to downstream events, and tests whether event matching changes across climate conditioned monsoon years and intervening storage gradients.

## Repository contents

`scripts` contains the analysis and figure building scripts.


## Data

The primary source dataset is CAMELS IND version 2.2.

Dataset DOI: `10.5281/zenodo.14999580`

Associated article DOI: `10.5194/essd-17-461-2025`

Raw source files are not stored in this repository. Download them from Zenodo, or use the downloader in this repository where allowed by the source server.

The climate indices used by the workflow are official ONI and DMI text products. Their local checks and processing notes are recorded in `data/manifests`.

## Setup

Create a Python environment and install the required packages.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Some spatial preprocessing scripts need GDAL. On macOS, GDAL is often easiest to install with Conda or Homebrew before installing the Python package.

## Basic use

Download CAMELS IND metadata.

```bash
python3 scripts/download_data.py metadata
```

List the source files available from the Zenodo record.

```bash
python3 scripts/download_data.py list-camels-ind
```

Download the streamflow sufficient archive.

```bash
python3 scripts/download_data.py download-camels-ind-sufficient
```

Download the climate indices.

```bash
python3 scripts/download_climate_indices.py
```

Run the main processing and analysis scripts in the order shown in `docs/reproduction.md`.

## Main outputs

The core result tables are written under `data/processed`.

The main quality check notes are written under `data/manifests`.

The manuscript figures are written under `figures`.

The ESIN submission package can be rebuilt with:

```bash
python3 scripts/build_esin_reframed_submission_package.py
```

## Interpretation rules

The workflow uses association language. It does not claim causal detection or attribution.

CAMELS IND LSTM predicted streamflow is not used as naturalised flow. It is treated only as a gap filling or sensitivity product.

The event matching results are interpreted as nested catchment drought coherence and synchrony, not as direct routed propagation.

## License

The code in this repository is released under the MIT License. The source datasets keep their own licenses and citation requirements.
