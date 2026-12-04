# CSS-Democratic-Authoritarian-Sentiment

Reproduction project for Mochtak (2025), *Chasing the Authoritarian Spectre: Detecting Authoritarian Discourse with Large Language Models*.

This stage contains the dependency setup, data-loading utilities, preprocessing, and exploratory data analysis. It deliberately does **not** load or run the `authdetect` model.

## Project structure

```text
CSS-Democratic-Authoritarian-Sentiment/
├── data/
│   ├── raw/                 # Downloaded source data; not committed
│   ├── interim/             # Intermediate processed data; not committed
│   └── processed/           # Analysis-ready data; not committed
├── notebooks/
│   └── 01_preprocessing_eda.ipynb
├── src/css_das/
│   ├── config.py            # Paths and project configuration
│   ├── data.py              # File discovery and loading
│   ├── preprocessing.py     # Text cleaning and three-sentence windows
│   └── eda.py               # Summary tables and plots
├── reports/figures/         # Generated figures
├── pyproject.toml
└── README.md
```

## Setup with `uv`

Install `uv`, then run:

```bash
uv sync
uv run python -m ipykernel install --user --name css-das --display-name "CSS-DAS (uv)"
uv run jupyter notebook
```

Open `notebooks/01_preprocessing_eda.ipynb` and select the `CSS-DAS (uv)` kernel.

The notebook expects downloaded files under `data/raw/`. Because the Zenodo release may contain several file formats and filenames, the first cells inspect available files rather than assuming a single filename. Update the `RAW_DATA_PATH` cell once the replication archive is downloaded.

## Reproduction boundary

This notebook covers only:

- dependency and environment verification;
- raw-file discovery and loading;
- basic text and metadata inspection;
- conservative text normalization;
- three-sentence window construction;
- descriptive EDA and exported figures.

Model inference, classification thresholds, document aggregation, and replication statistics are intentionally deferred to a later notebook.

## Data and citation

Use the authors' Zenodo replication release (v1.02) and cite:

> Mochtak, Michal. 2025. “Chasing the Authoritarian Spectre: Detecting Authoritarian Discourse with Large Language Models.” *European Journal of Political Research* 64(3): 1304–1325. https://doi.org/10.1111/1475-6765.12740.

Do not commit downloaded or derived data. See `.gitignore` for the intended local paths.
