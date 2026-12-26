# Paper Reproducibility Guide

This directory contains cohort metadata, locked model specifications, the H&E registration quality-control ledger, clinical and immunotherapy signature registries, summary tables, and plotting scripts accompanying the **VirtualBiopsy** manuscript.

## Public Data Accessions

All spatial transcriptomics and paired clinical biopsy–resection cohorts are publicly available on NCBI GEO (see [`GEO_ACCESSIONS.csv`](GEO_ACCESSIONS.csv)), alongside TCGA-LUAD primary tumor RNA-seq and curated survival outcomes from the GDC / TCGA-CDR resource:

| Role | Accessions |
| --- | --- |
| Development (6 Visium cohorts, 124 sections) | `GSE307534`, `GSE316274`, `GSE273378`, `GSE210616`, `GSE283052`, `GSE278936` |
| External Validation (2 Visium cohorts, 59 sections) | `GSE268014`, `GSE270678` |
| Clinical Concordance (2 paired cohorts, 36 pairs) | `GSE298714`, `GSE72220` |
| Survival Simulation (primary bulk RNA-seq + survival) | `TCGA-LUAD` (`TCGA-CDR`) |

## Included Specifications, Registries, and QC Files

- `locks/VB_HIST_FROZEN_SPEC.json`: Selected `VB-Hist` configuration (`ms_raw`, `alpha = 0.75`, `owkin/phikon-v2` commit `2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd`).
- `locks/FM_METADATA.json`: Architecture and scale metadata for the frozen `owkin/phikon-v2` encoder.
- `locks/CLINICAL_SIGNATURES_REGISTRY.json`: Eight published prognostic signatures and exact gene weights used in evaluation.
- `locks/IMMUNO_SIGNATURES_REGISTRY.json`: Six immunotherapy-related signatures and exact gene weights.
- `qc/HE_QC_LEDGER.csv`: Registration completeness (`frac_in_bounds`) and stain-contrast (`std(R - G)`) audit across all 183 Visium H&E images.
- `tables/Table1_Cohort_Master_Census.csv`: Cohort summary covering all 10 GEO datasets plus TCGA-LUAD.
- `tables/Table2_Translational_Operating_Boundaries.csv`: Operating regimes, external performance, compute requirements, and scope.
- `../examples/qupath_tma/`: Fifteen validated QuPath GeoJSON 3-core TMA punch files across five showcase sections plus `QUPATH_EXPORT_MANIFEST.csv`.

## Reproducing Figures

Install the optional plotting dependencies from the repository root:

```bash
pip install -e ".[figures]"
```

The plotting scripts in `figures/` read intermediate benchmark/validation archives and H&E thumbnails using environment variables:

| Environment Variable | Default Path | Contents |
| --- | --- | --- |
| `VB_ARCHIVE_DIR` | `data/archives` | Processed validation/benchmark archives (distributed separately via Source Data deposit) |
| `VB_HE_DIR` | `data/he_assets` | Cropped H&E thumbnail images for public Visium sections |
| `VB_OUT_DIR` | `outputs/figures` (main) / `outputs/supp_figures` (supp) | Destination directory for exported figures |

Large raw GEO downloads, model weights, image caches, and high-resolution TIFF outputs are excluded from this repository to keep it lightweight.
