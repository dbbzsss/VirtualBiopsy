# VirtualBiopsy

**Geometry-only multi-core spatial sampling optimization and biomarker robustness auditing for spatial transcriptomics.**

`VirtualBiopsy` (`VB-0.5R`) selects multi-core sampling layouts on 10x Visium tissue masks using a Euclidean kernel mean discrepancy (MMD²) objective with length scale `ell = 0.5 * R_eq` (where `R_eq` is the area-equivalent radius of the tissue mask). It operates **strictly without target RNA counts, cell-type annotations, or deconvolution**, and pairs layout planning with standardized 49-Hallmark molecular representativeness auditing.

## Key Highlights

- **Zero-RNA spatial planning**: `read_mask` enforces a strict geometry-only input schema (`ij`, `mask`, `pitch_mm`) and rejects any array containing expression counts.
- **Multi-core advantage**: Across 6 cancer types, 8 Visium cohorts (183 whole sections; 145* patient-specimen units), plus 36 real clinical paired biopsy–resection specimens, 3-core `VB-0.5R` consistently outperforms random feasible sampling and maximum-coverage baselines in eligible sections.
- **Independent cross-cancer validation**: Evaluated without re-tuning on head and neck squamous cell carcinoma (`GSE268014`, n = 25 evaluable) and gastric cancer (`GSE270678`, n = 19 evaluable), reducing 49-Hallmark standardized MSE by 7.2% and 4.5% versus maximum-coverage, respectively.
- **Fast on CPU**: Runs in ~9.6–14.2 s per section on 2 CPU threads with no GPU required (optional CUDA acceleration is supported when available).

*\*Historical LUAD cohort `GSE316274` (CMC) uses proxy patient identifiers (10–12 units across analysis stages); exact per-cohort counts are documented in `paper_reproducibility/tables/Table1_Cohort_Master_Census.csv`.*

## Installation

### From source (pip)

```bash
git clone https://github.com/dbbzsss/VirtualBiopsy.git
cd VirtualBiopsy
pip install -e .
```

Optional extras for reproducing manuscript figures or running pytest:

```bash
pip install -e ".[figures,dev]"
```

### Conda environment

```bash
conda env create -f environment.yml
conda activate virtualbiopsy
```

## Quickstart

### 1. Command-line interface (CLI)

Plan a 3-core layout (`total area = 3.2 mm²`, `min coverage = 0.70`) on the included real public HNSCC Visium tissue mask (`examples/GSM8283897_mask.npz`):

```bash
virtualbiopsy plan \
  --mask examples/GSM8283897_mask.npz \
  --slide GSM8283897 \
  --cores 3 \
  --pool 1x \
  --device cpu \
  --output outputs/gsm8283897_3core.json
```

Use `--pool 4x` to evaluate the 4× expanded candidate pool, or `--shape strip` (`--cores 1`) for a single rectangular strip layout.

Evaluate pre-locked signed signature score vectors against a reference cohort SD vector using `virtualbiopsy report`:

```bash
virtualbiopsy report \
  --scored scored_vectors.json \
  --scale reference_scale.json \
  --expected-scale-sha256 <SHA256> \
  --output outputs/postlock_report.json
```

### 2. Python API

```python
from virtualbiopsy import read_mask, plan_sampling, summarize

ij, mask, pitch_mm = read_mask("examples/GSM8283897_mask.npz")
plan = plan_sampling(ij, mask, pitch_mm, slide="GSM8283897", layer="whole", device="cpu", expanded=False)
summary = summarize(plan, pool="1x", cores=3)

print("Eligible episodes:", sum(ep["by_method"]["M3 geometric 0.5R"]["status"] != "INFEASIBLE" for ep in summary["episodes"]))
```

### 3. Runnable demo

```bash
python examples/quickstart_demo.py --cores 3 --pool 1x
```

Pass `--save-plot outputs/demo_layout.png` to export a 2-panel preview of the tissue mask and the selected 3-core layout.

## Geometry-Only Input Format

`read_mask()` accepts an `.npz` file containing **only** the following three keys:

| Key | Type / Shape | Description |
| --- | --- | --- |
| `ij` | `int64`, `(N, 2)` | Unique staggered Visium integer `(row, col)` coordinates satisfying `(row - col) % 2 == 0` |
| `mask` | `bool` or `{0, 1}`, `(N,)` | Binary whole-section tissue indicator |
| `pitch_mm` | scalar `float` | Center-to-center spot pitch in millimeters (default `0.1` mm for standard 10x Visium) |

Any `.npz` containing additional keys (such as expression counts or annotations) raises a `ValueError` to guarantee strict separation between geometry planning and molecular evaluation.

## Empirical Operating Regimes

| Workflow | Recommended Input Regime | vs Random MSE | vs Max-Cov MSE | Target RNA Needed | Status |
| --- | --- | --- | --- | --- | --- |
| **3-core `VB-0.5R`** | Whole-section mask; empirical high-yield region (`Area >= 15 mm²`, `Edge < 40%`) | −23.6% (`n = 44` pooled) | −10.1% (`n = 44` pooled) | No | Evaluated in external datasets |
| **2-core `VB-0.5R` or Strip** | Small, irregular, or fragmented sections (`Area < 15 mm²` or `Edge >= 40%`) | −25.0% (`n = 45` pooled) | −3.7% (`n = 45` pooled) | No | Boundary |
| **Biomarker Robustness Audit** | Reference Visium cohort + fixed gene signature weights | N/A | N/A | Reference only | Evaluated in external datasets |
| **In Vivo Preoperative Biopsy** | CT / ultrasound only (no whole-section boundary) | N/A | N/A | N/A | Out of scope |

## Repository Structure

```text
VirtualBiopsy/
├── src/virtualbiopsy/          # Core geometry-only planner, CLI, and assessment API
│   ├── __init__.py             # Public exports & version
│   ├── cli.py                  # `virtualbiopsy plan` and `virtualbiopsy report` CLI
│   ├── engine.py               # Mask validation, multi-core planning, and summary helpers
│   ├── geom_reference.py       # Hex-grid circle/strip sampling kernels (CPU/CUDA)
│   ├── geometry_opt.py         # Euclidean 0.5R kernel mean discrepancy (MMD²) evaluator
│   ├── legacy_geometry.py      # Deterministic candidate streams & baseline objectives
│   └── assessment.py           # Standardized 49-Hallmark loss & retrospective Oracle49
├── examples/
│   ├── synthetic_Visium_mask.npz
│   ├── GSM8283897_mask.npz     # Public HNSCC Visium tissue mask (GSE268014)
│   └── quickstart_demo.py      # Runnable end-to-end demo
├── tests/
│   └── test_virtualbiopsy.py   # Unit tests covering isolation, determinism, API, and CLI
├── paper_reproducibility/
│   ├── GEO_ACCESSIONS.csv      # 10 public GEO cohorts (8 Visium + 2 clinical paired)
│   ├── tables/                 # Cohort census and translational boundary CSV tables
│   ├── figures/                # Path-parameterized scripts for Figs. 1–6 and S1–S4
│   └── README.md               # Instructions for reproducing manuscript figures
├── environment.yml
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

## Public Data Cohorts

All analyses rely exclusively on public NCBI GEO datasets listed in [`paper_reproducibility/GEO_ACCESSIONS.csv`](paper_reproducibility/GEO_ACCESSIONS.csv):

- **Spatial Visium development (6 cohorts, 124 sections)**: `GSE307534` (LUAD), `GSE316274` (LUAD), `GSE273378` (LUAD), `GSE210616` (TNBC), `GSE283052` (CRC), `GSE278936` (Prostate)
- **Independent spatial Visium validation (2 cohorts, 59 sections)**: `GSE268014` (HNSCC), `GSE270678` (Gastric)
- **Clinical paired biopsy–resection concordance (2 cohorts, 36 pairs)**: `GSE298714` (LUAD), `GSE72220` (Prostate)

## License

This project is released under the [MIT License](LICENSE).
