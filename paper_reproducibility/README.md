# Paper Reproducibility Guide

This directory contains cohort metadata, summary tables, and path-parameterized plotting scripts used to generate Figures 1–6 and Supplementary Figures S1–S4 of the **VirtualBiopsy** manuscript.

## Public Data Accessions

All spatial transcriptomics and clinical paired biopsy–resection cohorts are publicly available on NCBI GEO (see [`GEO_ACCESSIONS.csv`](GEO_ACCESSIONS.csv)):

| Role | Accessions |
| --- | --- |
| Development (6 Visium cohorts, 124 sections) | `GSE307534`, `GSE316274`, `GSE273378`, `GSE210616`, `GSE283052`, `GSE278936` |
| Independent External Validation (2 Visium cohorts, 59 sections) | `GSE268014`, `GSE270678` |
| Clinical Concordance (2 paired cohorts, 36 pairs) | `GSE298714`, `GSE72220` |

## Tables

- `tables/Table1_Cohort_Master_Census.csv`: Master census of all 10 cohorts, modalities, section counts, and evaluable patient-specimen units.
- `tables/Table2_Translational_Operating_Boundaries.csv`: Empirical operating regimes (`Area >= 15 mm²`, `Edge < 40%`), CPU wall times, and scope boundaries.

## Reproducing Figures

Install the optional plotting dependencies from the repository root:

```bash
pip install -e ".[figures]"
```

The plotting scripts in `figures/` read intermediate benchmark/validation archives and H&E thumbnails using environment variables instead of hardcoded local paths:

| Environment Variable | Default Path | Contents |
| --- | --- | --- |
| `VB_ARCHIVE_DIR` | `data/archives` | Processed validation/benchmark archives (distributed separately via Zenodo / Source Data deposit upon publication) |
| `VB_HE_DIR` | `data/he_assets` | Cropped H&E thumbnail images for public Visium sections |
| `VB_OUT_DIR` | `outputs/figures` (main) / `outputs/supp_figures` (supp) | Destination directory for exported PNG/PDF/SVG/TIFF figures |

Example (Bash):

```bash
export VB_ARCHIVE_DIR=/path/to/archives
export VB_HE_DIR=/path/to/he_assets
export VB_OUT_DIR=outputs/figures
python paper_reproducibility/figures/make_fig5_nature.py
```

Example (PowerShell):

```powershell
$env:VB_ARCHIVE_DIR = "data\archives"
$env:VB_HE_DIR = "data\he_assets"
$env:VB_OUT_DIR = "outputs\figures"
python paper_reproducibility\figures\make_fig5_nature.py
```

Large raw GEO downloads, processed archives, and high-resolution TIFF outputs are intentionally excluded from this Git repository to keep the codebase lightweight and fast to clone.
