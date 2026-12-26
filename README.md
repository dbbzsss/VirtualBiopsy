# VirtualBiopsy

**Histology- and geometry-guided multi-core tissue sampling for molecular representativeness in spatial transcriptomics.**

`VirtualBiopsy` selects equal-area, non-overlapping multi-core sampling layouts on 10x Visium tissue sections by minimizing kernel mean discrepancy (MMD²) between sampled regions and the full tissue section. It provides two complementary modes:

- **`VB-Geom`** (geometry-based): uses only the binary tissue mask and hexagonal lattice coordinates with an exponential spatial kernel (`ell = 0.5 * R_eq`).
- **`VB-Hist`** (histology-guided): combines spatial coverage matching with multi-scale (200 / 400 µm) H&E morphological embeddings extracted via frozen [`owkin/phikon-v2`](https://huggingface.co/owkin/phikon-v2) (`J(S) = 0.25 * MMD²_geom,std(S) + 0.75 * MMD²_morph,std(S)`).

## Key Highlights

- **Cross-cancer external validation**: Across independent head and neck squamous cell carcinoma (`GSE268014`, `n = 25`) and gastric cancer (`GSE270678`, `n = 19`) cohorts, `VB-Hist` reduced standardized 49-Hallmark MSE by **15.9%** versus maximum-coverage sampling (`−0.0322`, 95% CI `−0.0576` to `−0.0120`), **9.95%** versus `VB-Geom` (`31/44` patients improved), and **31.9%** versus random sampling, winning both cancer types in **46/49** gene sets.
- **Clinical and morphological fidelity**: `VB-Hist` achieved the lowest sampling error across **5/6** immunotherapy-related signatures, lowered unsupervised `K = 5` morphological niche divergence (JSD) by **37%** (`0.0529` vs `0.0840` for `VB-Geom`), and reduced `ORACLE-23` stage I–II survival risk-tier discordance from `51.7%` (clinical biopsy) and `31.4%` (random 1-core) to `20.1%` in TCGA-LUAD simulation.
- **Lightweight and QuPath-ready**: Geometry planning runs in **9.6–14.2 s/section** on 2 CPU threads without GPU; planned 3-core punch coordinates export directly to QuPath GeoJSON (`examples/qupath_tma/`).
- **Reproducible specifications**: Includes frozen model specification (`paper_reproducibility/locks/VB_HIST_FROZEN_SPEC.json`), 183-section H&E QC ledger (`paper_reproducibility/qc/HE_QC_LEDGER.csv`), and clinical/immunotherapy signature registries.

## Installation

```bash
git clone https://github.com/dbbzsss/VirtualBiopsy.git
cd VirtualBiopsy
pip install -e .
```

Optional extras for `VB-Hist` feature extraction / clustering baselines, figure reproduction, or tests:

```bash
pip install -e ".[histology]"
pip install -e ".[figures,dev]"
```

## Quickstart

### 1. Command-line interface (`VB-Geom`)

```bash
virtualbiopsy plan \
  --mask examples/GSM8283897_mask.npz \
  --slide GSM8283897 \
  --cores 3 \
  --pool 1x \
  --device cpu \
  --output outputs/gsm8283897_3core.json
```

### 2. Python API (`VB-Geom` + `VB-Hist` + QuPath export)

```python
import numpy as np
from virtualbiopsy import (
    read_mask,
    plan_sampling,
    summarize,
    build_morph_repr,
    compute_kernel_mmd_sq,
    combine_geom_morph_scores,
    pick_min_tiebreak,
    extract_phikon2_spot_embeddings,
    export_cores_to_qupath_geojson,
)

# Geometry-based planning (VB-Geom)
ij, mask, pitch_mm = read_mask("examples/GSM8283897_mask.npz")
plan = plan_sampling(ij, mask, pitch_mm, slide="GSM8283897", layer="whole", device="cpu", expanded=False)
summary = summarize(plan, pool="1x", cores=3)

# Histology-guided ranking (VB-Hist) over a candidate pool given spot embeddings
# emb_raw = extract_phikon2_spot_embeddings(image_rgb, spot_xy_px, um_per_px, device="cuda")
# morph_feat = build_morph_repr(emb_raw, pca_dim=None, l2_norm=True)
# morph_mmd, _ = compute_kernel_mmd_sq(morph_feat, cand_indices_list, n_mask=int(mask.sum()), device="cpu")
# obj = combine_geom_morph_scores(geom_mmd, morph_mmd, pool_idx, alpha=0.75)
# best_idx = pick_min_tiebreak(pool_idx, obj, geom_mmd=geom_mmd)

# Export planned 3-core punch coordinates for QuPath v0.4+/v0.5+
# export_cores_to_qupath_geojson("outputs/sample_TMA.geojson", "GSM9226206", core_centers_px, radius_px, um_per_px, "VB_Hist")
```

### 3. Runnable demo

```bash
python examples/quickstart_demo.py --cores 3 --pool 1x
```

## Summary of External Performance

| Workflow | Input Regime | vs Random MSE | vs Max-Cov MSE | vs VB-Geom MSE | Compute | Status |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **`VB-Hist` (Phikon-v2, 2+3-core)** | Whole-section mask + paired H&E image | −31.9% (`n = 44`) | −15.9% (`n = 44`) | −9.95% (`n = 44`) | GPU / CPU | Evaluated in external cohorts |
| **3-core `VB-Geom`** | Whole-section mask (`Area >= 15 mm²`, `Edge < 40%`) | −23.6% (`3c, n = 44`) | −10.1% (`3c, n = 44`) | Reference | 9.6–14.2 s/sec (CPU) | Evaluated in external cohorts |
| **2-core `VB-Geom` or Strip** | Small, irregular, or fragmented sections | −25.0% (`2c, n = 45`) | −3.7% (`2c, n = 45`) | Reference | 9.6–14.2 s/sec (CPU) | Boundary |
| **Signature Stability Audit** | Reference Visium cohort + fixed signature weights | N/A | N/A | N/A | < 5 s/sec (CPU) | Evaluated in external cohorts |
| **In Vivo Preoperative Biopsy** | CT / ultrasound only (no whole-section mask) | N/A | N/A | N/A | N/A | Out of scope |

## Repository Structure

```text
VirtualBiopsy/
├── src/virtualbiopsy/
│   ├── __init__.py             # Public exports & version (1.1.0)
│   ├── cli.py                  # `virtualbiopsy plan` and `virtualbiopsy report` CLI
│   ├── engine.py               # Mask validation, multi-core planning, and summary helpers
│   ├── geom_reference.py       # Hex-grid circle/strip sampling kernels (CPU/CUDA)
│   ├── geometry_opt.py         # Exponential spatial kernel MMD² evaluator
│   ├── legacy_geometry.py      # Deterministic candidate streams & baseline objectives
│   ├── histology.py            # VB-Hist (Phikon-v2), KMeans, GRTS, signature & discordance utilities
│   ├── qupath.py               # QuPath GeoJSON exporter and schema validator
│   └── assessment.py           # Standardized 49-Hallmark loss & retrospective Oracle49
├── examples/
│   ├── synthetic_Visium_mask.npz
│   ├── GSM8283897_mask.npz     # Public HNSCC Visium tissue mask (GSE268014)
│   ├── quickstart_demo.py
│   └── qupath_tma/             # 15 validated QuPath GeoJSON 3-core TMA files + manifest
├── tests/
│   └── test_virtualbiopsy.py   # Unit tests for VB-Geom, VB-Hist, QuPath, locks & QC schema
├── paper_reproducibility/
│   ├── GEO_ACCESSIONS.csv      # 10 public GEO cohorts (8 Visium + 2 clinical paired)
│   ├── locks/                  # Frozen VB-Hist spec, Phikon-v2 metadata & signature registries
│   ├── qc/                     # 183-section H&E registration & contrast QC ledger
│   ├── tables/                 # Cohort census (incl. TCGA-LUAD) and operating boundaries CSVs
│   ├── figures/                # Path-parameterized figure scripts
│   └── README.md
├── environment.yml
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

## Public Data Sources

- **Spatial Visium development (6 cohorts, 124 sections)**: `GSE307534` (LUAD, Peng), `GSE273378` (LUAD, Steiner), `GSE316274` (LUAD, CMC), `GSE210616` (TNBC), `GSE283052` (CRC), `GSE278936` (Prostate)
- **External Visium validation (2 cohorts, 59 sections)**: `GSE268014` (HNSCC), `GSE270678` (Gastric)
- **Paired clinical biopsy–resection (2 cohorts, 36 pairs)**: `GSE298714` (LUAD), `GSE72220` (Prostate)
- **Survival simulation**: `TCGA-LUAD` primary tumor RNA-seq + `TCGA-CDR` outcomes

## License

This project is released under the [MIT License](LICENSE).
