"""High-density Nature-Methods-grade Figure 3 for VirtualBiopsy (Fig03_final).

6 complementary panels (A-F) packing >400 verified real data points:
- A (Row 1): 4 real equal-area 3-core layouts on official H&E (GSM8283897,
  363 spots, 100% coverage) — Random, SBS, Max-Coverage, 0.5R kernel matching.
- B (Row 2 Left): 7 x 10 benchmark scorecard matrix (% MSE vs Random across
  4 geometries and 6 cohorts at 3 cores, with bold winner border per column).
- C (Row 2 Right): 294-point 49-Hallmark beeswarm + boxplot (3 cores, 0.5R vs
  Max-Coverage, 208/294 = 70.7% program wins).
- D (Row 3 Left): 6 x 3 bubble matrix of core-count interaction (color = % MSE
  change vs Max-Coverage, area = patient win fraction n_benefit / n_paired).
- E (Row 3 Middle): True 1:1 parity scatter (LUAD-trained prior vs pure 0.5R).
- F (Row 3 Right): Per-cohort x 4-geometry packing feasibility dot-track plus
  slim 3-row pooled feasibility bar (15,872 scheduled layouts per core count).

Bold UPPERCASE panel letters (A-F). Inline (LUAD) tags. Zero horizontal forest
plots. Zero internal workflow/audit/AI jargon.
"""
from __future__ import annotations

import os
import io
import json
import math
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
BENCH_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_BENCHMARK_REVIEW.zip"
HE_DIR = Path(os.environ.get("VB_HE_DIR", "data/he_assets"))
FIG_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_H_MM = 222.0

# Locked high-contrast colorblind-safe Nature palette
COL_05R = "#0072B2"       # Deep ocean blue (0.5R kernel / wins)
COL_MAXCOV = "#009E73"    # Sage emerald (Max-Coverage)
COL_SBS = "#E69F00"       # Amber gold (SBS)
COL_RAND = "#64748B"      # Slate gray (Random)
COL_LOSS = "#D55E00"      # Terracotta (losses)
COL_INK = "#111111"
COL_MUTED = "#525C66"
COL_GRID = "#E6E9ED"

COHORT_SHORT = {
    "GSE307534": "Peng (LUAD)",
    "GSE273378": "Steiner (LUAD)",
    "GSE316274": "CMC (LUAD)",
    "GSE210616": "TNBC",
    "GSE283052": "CRC",
    "GSE278936": "Prostate",
}
COHORT_2LINE = {
    "GSE307534": "Peng\n(LUAD)",
    "GSE273378": "Steiner\n(LUAD)",
    "GSE316274": "CMC\n(LUAD)",
    "GSE278936": "Prostate",
    "GSE210616": "TNBC",
    "GSE283052": "CRC",
}
COHORT_STYLE = {
    "GSE307534": ("#0072B2", "o"),
    "GSE273378": ("#2B8CBE", "s"),
    "GSE316274": ("#56B4E9", "^"),
    "GSE278936": ("#009E73", "D"),
    "GSE210616": ("#E69F00", "v"),
    "GSE283052": ("#D55E00", "P"),
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.titlesize": 7.55,
    "axes.titleweight": "normal",
    "axes.labelsize": 7.0,
    "axes.labelcolor": COL_INK,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": COL_INK,
    "ytick.color": COL_INK,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "legend.fontsize": 6.0,
    "legend.frameon": False,
    "text.color": COL_INK,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_csv(zf: zipfile.ZipFile, relpath: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(zf.read(relpath)))


def draw_pixel_scalebar(ax: plt.Axes, x0: float, x1: float, y0: float, y1: float,
                        px_len: float, label: str, pad_x: float = 0.055, pad_y: float = 0.060):
    w = x1 - x0
    h = y0 - y1
    bx0 = x0 + pad_x * w
    bx1 = bx0 + px_len
    by = y0 - pad_y * h
    pill_px = 0.028 * w
    ax.add_patch(FancyBboxPatch(
        (bx0 - pill_px, by - 0.068 * h),
        (bx1 - bx0) + 2 * pill_px,
        0.106 * h,
        boxstyle="round,pad=0.0,rounding_size=" + str(0.015 * h),
        facecolor="white", edgecolor="none", alpha=0.88, zorder=11,
    ))
    ax.plot([bx0, bx1], [by, by], color=COL_INK, lw=1.6, solid_capstyle="butt", zorder=12)
    ax.text((bx0 + bx1) / 2.0, by - 0.018 * h, label,
            ha="center", va="bottom", fontsize=6.05, fontweight="bold", color=COL_INK, zorder=12)


# ---------------------------------------------------------------------------
# ROW 1: Panel A — Real H&E + 4 exact 0.5R kernel mismatch maps Δ(x)
# ---------------------------------------------------------------------------
def draw_panel_a(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    he_img = Image.open(HE_DIR / "GSM8283897_hires.png").convert("RGB")
    he_arr = np.asarray(he_img)

    sf = json.loads((HE_DIR / "GSM8283897_scalefactors.json").read_text(encoding="utf-8"))
    hires_s = float(sf["tissue_hires_scalef"])

    tp = pd.read_csv(
        HE_DIR / "GSM8283897_tissue_positions.csv",
        header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    )
    mask = load_csv(zf_fig, "source_data/Fig03a_same_slice_mask.csv")
    mask["array_col"] = np.rint(mask["x_mm"] / 0.05).astype(int)
    mask["array_row"] = np.rint(mask["y_mm"] / (0.05 * math.sqrt(3.0))).astype(int)
    mrg = mask.merge(tp, on=["array_row", "array_col"], how="inner")
    assert len(mrg) == len(mask) == 4992
    assert (mrg["in_tissue_x"] == mrg["in_tissue_y"]).all()

    px_x_all = mrg["pxl_col"].to_numpy(dtype=float) * hires_s
    px_y_all = mrg["pxl_row"].to_numpy(dtype=float) * hires_s
    X = np.c_[mrg["x_mm"].to_numpy(dtype=float), mrg["y_mm"].to_numpy(dtype=float), np.ones(len(mrg))]
    ax_coef, *_ = np.linalg.lstsq(X, px_x_all, rcond=None)
    ay_coef, *_ = np.linalg.lstsq(X, px_y_all, rcond=None)
    resid = np.hypot(X @ ax_coef - px_x_all, X @ ay_coef - px_y_all)
    assert resid.max() < 0.5, f"GSM8283897 affine residual too large: {resid.max()}"
    px_per_mm = 0.5 * (math.hypot(ax_coef[0], ay_coef[0]) + math.hypot(ax_coef[1], ay_coef[1]))

    # Exact in-tissue subset (4,048 spots) for 0.5R kernel witness mismatch field Δ(x)
    in_t_mask = mrg["in_tissue_x"].to_numpy() == 1
    in_df = mrg[in_t_mask].reset_index(drop=True)
    xy_in = in_df[["x_mm", "y_mm"]].to_numpy(dtype=float)
    tx = in_df["pxl_col"].to_numpy(dtype=float) * hires_s
    ty = in_df["pxl_row"].to_numpy(dtype=float) * hires_s
    ord_to_i = {int(o): i for i, o in enumerate(in_df["ordinal"].to_numpy(dtype=int))}

    D = cdist(xy_in, xy_in)
    r_eq = math.sqrt(len(xy_in) * (0.05 * 0.05 * math.sqrt(3.0) * 2.0) / math.pi)
    ell = 0.5 * r_eq  # 1.670 mm — matches diagnostic MMD^2 to 4 decimal places
    K = np.exp(-D / ell)
    k_omega = K.mean(axis=1)

    pad_px = 68.0
    cx0, cx1 = max(0.0, float(tx.min()) - pad_px), min(float(he_arr.shape[1]), float(tx.max()) + pad_px)
    cy0, cy1 = max(0.0, float(ty.min()) - pad_px), min(float(he_arr.shape[0]), float(ty.max()) + pad_px)
    span = max(cx1 - cx0, cy1 - cy0)
    mid_x, mid_y = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    bx0, bx1 = mid_x - span / 2.0, mid_x + span / 2.0
    by0, by1 = mid_y + span / 2.0, mid_y - span / 2.0

    cent = load_csv(zf_fig, "source_data/Fig03a_same_slice_centres.csv")
    diag = load_csv(zf_fig, "source_data/Fig03a_layouts_diagnostics.csv")

    core_r_px = 0.58 * px_per_mm
    y_r1 = 0.764
    h_r1 = 0.148
    w_sub = 0.172
    gap_map = 0.014
    x_a1 = 0.036
    # Leave a slightly wider gap after A1 for the crisp vertical separator
    x_maps = [0.228 + k * (w_sub + gap_map) for k in range(4)]

    # A1: Official full-color H&E reference
    ax_he = fig.add_axes([x_a1, y_r1, w_sub, h_r1])
    ax_he.imshow(he_arr, origin="upper")
    ax_he.set_xlim(bx0, bx1)
    ax_he.set_ylim(by0, by1)
    ax_he.set_aspect("equal")
    ax_he.set_xticks([])
    ax_he.set_yticks([])
    for sp in ax_he.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.75)
    draw_pixel_scalebar(ax_he, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm")
    ax_he.set_title("H&E histology\n(GSM8283897)", fontsize=6.65, linespacing=1.18, pad=4.0)

    # Crisp divider separating H&E reference from the 4 mismatch maps
    fig.add_artist(Line2D([0.218, 0.218], [y_r1 - 0.004, y_r1 + h_r1 + 0.022],
                          color="#E2E8F0", lw=0.85, transform=fig.transFigure))

    methods = [
        ("Random", "Random"),
        ("SBS", "SBS"),
        ("MaxCov", "Max-Coverage"),
        ("0.5R", "VirtualBiopsy (VB-0.5R)"),
    ]
    vlim = 0.15
    cmap_m = mpl.colormaps["RdBu_r"]
    sc_last = None

    for k, (mkey, mtitle) in enumerate(methods):
        ax = fig.add_axes([x_maps[k], y_r1, w_sub, h_r1])
        ax.set_facecolor("#F8FAFC")

        fp = load_csv(zf_fig, f"source_data/Fig03a_same_slice_footprint_{mkey}.csv")
        idx = np.array([ord_to_i[int(o)] for o in fp["global_ordinal"].to_numpy()])
        delta = K[:, idx].mean(axis=1) - k_omega
        mmd_calc = float(K[np.ix_(idx, idx)].mean() - 2.0 * K[:, idx].mean() + k_omega.mean())
        mmd_ref = float(diag[diag["method"] == mkey]["MMD2"].iloc[0])
        assert abs(mmd_calc - mmd_ref) < 5e-4, f"{mkey}: calc={mmd_calc:.5f} vs ref={mmd_ref:.5f}"

        blind_pct = float((D[:, idx].min(axis=1) > 1.5).mean() * 100.0)
        sc_last = ax.scatter(tx, ty, c=delta, cmap=cmap_m, vmin=-vlim, vmax=vlim,
                             s=2.45, marker="o", linewidths=0, rasterized=True, zorder=2)

        # Overlay the 3 exact circular core rings + dashed triangle + numbered centers
        cm = cent[cent["method"] == mkey].sort_values("core")
        xc_mm = cm["x_mm"].to_numpy(dtype=float)
        yc_mm = cm["y_mm"].to_numpy(dtype=float)
        Xc = np.c_[xc_mm, yc_mm, np.ones(len(cm))]
        cx_px = Xc @ ax_coef
        cy_px = Xc @ ay_coef

        tri = np.c_[cx_px, cy_px]
        ax.add_patch(Polygon(tri, closed=True, fill=False, edgecolor="#1E293B",
                             ls="--", lw=0.75, alpha=0.65, zorder=4))
        for ci, (px, py) in enumerate(zip(cx_px, cy_px), start=1):
            ax.add_patch(Circle((px, py), radius=core_r_px, fill=False,
                                edgecolor="white", lw=2.0, alpha=0.92, zorder=5))
            ax.add_patch(Circle((px, py), radius=core_r_px, fill=False,
                                edgecolor=COL_INK, lw=1.05, zorder=6))
            ax.scatter([px], [py], s=32, color=COL_INK, edgecolor="white", lw=0.6, zorder=7)
            ax.text(px, py, str(ci), ha="center", va="center",
                    fontsize=5.2, fontweight="bold", color="white", zorder=8)

        ax.set_xlim(bx0, bx1)
        ax.set_ylim(by0, by1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        is_best = (mkey == "0.5R")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(COL_05R if is_best else "#CBD5E1")
            sp.set_linewidth(1.25 if is_best else 0.72)

        ax.set_title(
            f"{mtitle}\nMMD² = {mmd_ref:.3f} · Blind {blind_pct:.0f}%",
            fontsize=6.45,
            fontweight="bold" if is_best else "normal",
            color=COL_05R if is_best else COL_INK,
            linespacing=1.18,
            pad=4.0,
        )

    # Shared compact diverging colorbar centered neatly under A2-A5
    cax_a = fig.add_axes([0.338, 0.738, 0.506, 0.0095])
    cb_a = fig.colorbar(sc_last, cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([-0.15, 0.0, 0.15])
    cb_a.set_ticklabels(["−0.15  (under-sampled)", "0  (balanced)", "+0.15  (over-sampled)"])
    cb_a.ax.tick_params(labelsize=5.75, length=2, pad=1.5)
    cb_a.outline.set_linewidth(0.45)
    cax_a.set_xlabel(
        r"Spatial representation mismatch $\Delta(x) = K_S(x) - K_\Omega(x)$  "
        r"($\ell = 0.5 R_{\mathrm{eq}} = 1.67\ \mathrm{mm}$; 3 cores, 363 spots; Blind: $d > 1.5\ \mathrm{mm}$)",
        fontsize=5.9, labelpad=2.0, color=COL_MUTED,
    )
    fig.text(0.014, 0.958, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 2 LEFT: Panel B — 7 x 10 Benchmark Scorecard Matrix (% MSE vs Random)
# ---------------------------------------------------------------------------
def draw_panel_b_scorecard(fig: plt.Figure, s_hall: pd.DataFrame):
    methods = [
        ("M3 geometric 0.5R", "VirtualBiopsy"),
        ("Maximum-coverage", "Max-Coverage"),
        ("Center-based", "Center-based"),
        ("Spatially balanced sampling", "SBS"),
        ("Max-dispersion", "Max-dispersion"),
        ("Random-feasible", "Random"),
        ("Edge-aware", "Edge-aware"),
    ]
    m_keys = [m[0] for m in methods]
    m_lbls = [m[1] for m in methods]

    scens = ["FIXED_STRIP", "FIXED_CIRCULAR_CORE", "FIXED_TWO_CORES", "FIXED_THREE_CORES"]
    scen_lbls = ["Strip", "1 core", "2 cores", "3 cores"]
    cohorts = ["GSE307534", "GSE273378", "GSE316274", "GSE210616", "GSE283052", "GSE278936"]
    col_lbls = scen_lbls + [COHORT_SHORT[c] for c in cohorts]

    left = s_hall[s_hall["scenario"].isin(scens)].groupby(["method", "scenario"])["pct_vs_rand"].mean().unstack()[scens].loc[m_keys]
    right = s_hall[s_hall["scenario"] == "FIXED_THREE_CORES"].groupby(["method", "accession"])["pct_vs_rand"].mean().unstack()[cohorts].loc[m_keys]
    mat = pd.concat([left, right], axis=1).to_numpy(dtype=float)

    ax_b = fig.add_axes([0.118, 0.432, 0.410, 0.194])
    im = ax_b.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-35.0, vmax=35.0, interpolation="nearest")

    # Crisp white cell borders + bold black border around #1 winner (min MSE) in each column
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            tc = "white" if abs(val) > 21.5 else COL_INK
            txt = "0" if abs(val) < 0.05 else f"{val:+.0f}"
            is_win = (i == int(np.argmin(mat[:, j])))
            ax_b.text(j, i, txt, ha="center", va="center",
                      fontsize=5.85, fontweight="bold" if is_win else "normal", color=tc, zorder=3)
            ax_b.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                     edgecolor="white", lw=0.75, zorder=2))
            if is_win:
                ax_b.add_patch(Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False,
                                         edgecolor=COL_INK, lw=1.25, zorder=4))

    # Crisp divider separating "By geometry" and "3 cores by cohort"
    ax_b.axvline(3.5, color="white", lw=2.2, zorder=5)
    ax_b.axvline(3.5, color="#475569", lw=0.65, ls="--", zorder=6)

    # Clean top column-group headers
    ax_b.text(1.5, -0.68, "By geometry", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COL_MUTED)
    ax_b.text(6.5, -0.68, "3 cores by cohort", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=COL_MUTED)

    ax_b.set_xticks(range(len(col_lbls)))
    ax_b.set_xticklabels(col_lbls, fontsize=5.85, rotation=32, ha="right")
    ax_b.set_yticks(range(len(m_lbls)))
    ax_b.set_yticklabels(m_lbls, fontsize=6.25)
    # Highlight our algorithm prominently in bold ocean blue
    yt_b = ax_b.get_yticklabels()
    yt_b[0].set_color(COL_05R)
    yt_b[0].set_fontweight("bold")
    ax_b.tick_params(axis="y", length=0, pad=2.5)
    ax_b.tick_params(axis="x", length=1.8, pad=1.8)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.55)

    # Compact horizontal colorbar cleanly top-right of Panel B
    cax_b = fig.add_axes([0.398, 0.660, 0.130, 0.0085])
    cb_b = fig.colorbar(im, cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([-30, 0, 30])
    cb_b.set_ticklabels(["−30%", "0", "+30%"])
    cb_b.ax.tick_params(labelsize=5.55, length=1.8, pad=1.2)
    cb_b.outline.set_linewidth(0.45)
    cax_b.xaxis.set_ticks_position("top")
    cax_b.set_title("MSE vs random (box = best)", fontsize=5.55, pad=8.5, color=COL_MUTED)

    fig.text(0.014, 0.664, "Benchmark scorecard (49 Hallmarks)", fontsize=7.55, ha="left", va="bottom", color=COL_INK)
    fig.text(0.014, 0.686, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 2 RIGHT: Panel C — 294-point 49-Hallmark Beeswarm + Boxplot (3 cores)
# ---------------------------------------------------------------------------
def draw_panel_c_beeswarm(fig: plt.Figure, s_hall: pd.DataFrame):
    s3 = s_hall[s_hall["scenario"] == "FIXED_THREE_CORES"].copy()
    mc = s3[s3["method"] == "Maximum-coverage"].set_index(["accession", "signature"])["method_mse"]
    m3 = s3[s3["method"] == "M3 geometric 0.5R"].copy()
    m3["pct_vs_mc"] = (m3["method_mse"] / m3.set_index(["accession", "signature"]).index.map(mc) - 1.0) * 100.0

    order = ["GSE307534", "GSE273378", "GSE316274", "GSE278936", "GSE210616", "GSE283052"]
    ax_c = fig.add_axes([0.602, 0.432, 0.372, 0.214])

    ax_c.axhspan(-46.0, 0.0, facecolor=COL_05R, alpha=0.045, zorder=0)
    ax_c.axhline(0.0, color="#64748B", ls="--", lw=0.8, zorder=1)
    ax_c.text(0.02, -43.5, "↓ Favors VB-0.5R", fontsize=5.8, color=COL_05R, va="bottom", ha="left")

    rng = np.random.default_rng(20261220)
    total_wins = int((m3["pct_vs_mc"] < 0).sum())
    total_n = len(m3)

    for xi, acc in enumerate(order):
        vals = m3[m3["accession"] == acc]["pct_vs_mc"].to_numpy(dtype=float)
        wins = int((vals < 0).sum())
        # Compact white boxplot underneath
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        lo_w, hi_w = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
        ax_c.plot([xi, xi], [lo_w, hi_w], color="#475569", lw=0.85, zorder=2)
        ax_c.add_patch(Rectangle((xi - 0.19, q25), 0.38, q75 - q25,
                                 facecolor="white", edgecolor="#334155", lw=0.75, alpha=0.92, zorder=3))
        ax_c.plot([xi - 0.19, xi + 0.19], [med, med], color=COL_INK, lw=1.45, zorder=5)

        # All 49 individual Hallmark dots with deterministic jitter
        jit = rng.uniform(-0.27, 0.27, size=len(vals))
        cols = np.where(vals < 0, COL_05R, COL_LOSS)
        ax_c.scatter(xi + jit, vals, s=8.5, c=cols, alpha=0.62,
                     linewidths=0, zorder=4, rasterized=True)

        # Exact win fraction cleanly above each cohort
        w_col = COL_05R if wins > 24 else COL_LOSS
        ax_c.text(xi, 29.8, f"{wins}/49", ha="center", va="bottom",
                  fontsize=5.9, fontweight="bold", color=w_col)

    ax_c.set_xticks(range(len(order)))
    ax_c.set_xticklabels([COHORT_2LINE[c] for c in order], fontsize=5.85, linespacing=1.12)
    ax_c.set_xlim(-0.55, 5.55)
    ax_c.set_ylim(-46.0, 36.8)
    ax_c.set_yticks([-40, -20, 0, 20])
    ax_c.set_yticklabels(["−40%", "−20%", "0%", "+20%"])
    ax_c.yaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_c.set_ylabel("VB-0.5R vs Max-Coverage (%)", fontsize=6.9, labelpad=2.0)
    ax_c.set_title(f"Program-level wins ({total_wins}/{total_n}, {total_wins/total_n*100:.1f}%)",
                   fontsize=7.3, loc="left", pad=13)
    ax_c.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="", markersize=3.8, color=COL_05R, label="VB-0.5R lower"),
        Line2D([0], [0], marker="o", linestyle="", markersize=3.8, color=COL_LOSS, label="Max-Cov lower"),
    ], loc="lower right", bbox_to_anchor=(1.01, 1.00), ncol=2,
        fontsize=5.65, handletextpad=0.25, columnspacing=0.8, frameon=False)
    fig.text(0.542, 0.686, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 3 LEFT: Panel D — 6 x 3 Bubble Matrix (core count x patient win fraction)
# ---------------------------------------------------------------------------
def draw_panel_d_bubbles(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    df = load_csv(zf_fig, "source_data/Fig03b_historical_by_core_count.csv")
    df["pct"] = (df["loss_ratio"] - 1.0) * 100.0
    df["win_frac"] = df["n_benefit"] / df["n_paired_patients"]

    order = ["GSE307534", "GSE273378", "GSE316274", "GSE278936", "GSE210616", "GSE283052"]
    ax_d = fig.add_axes([0.122, 0.098, 0.198, 0.194])

    cmap_d = mpl.colormaps["RdBu_r"]
    norm_d = mpl.colors.Normalize(vmin=-22.0, vmax=22.0)

    # Subtle row/column guide grid
    for r in range(len(order)):
        ax_d.axhline(r, color="#EEF2F6", lw=0.6, zorder=0)
    for c in range(3):
        ax_d.axvline(c, color="#EEF2F6", lw=0.6, zorder=0)

    for yi, acc in enumerate(order[::-1]):  # Peng at top (y=5), CRC at bottom (y=0)
        for xi, op in enumerate([1, 2, 3]):
            rec = df[(df["accession"] == acc) & (df["operation"] == op)].iloc[0]
            pct = float(rec["pct"])
            wf = float(rec["win_frac"])
            nb = int(rec["n_benefit"])
            npd = int(rec["n_paired_patients"])
            sig = float(rec["ratio_ci_upper"]) < 1.0
            size = 48.0 + 250.0 * wf
            ax_d.scatter([xi], [yi], s=size, color=cmap_d(norm_d(pct)),
                         edgecolor=COL_INK if sig else "white",
                         linewidths=1.35 if sig else 0.75, zorder=3)
            # Clean exact win fraction label centered inside/just under bubble
            tc = "white" if abs(pct) > 12.5 else COL_INK
            star = "*" if sig else ""
            ax_d.text(xi, yi, f"{nb}/{npd}{star}", ha="center", va="center",
                      fontsize=5.0, fontweight="bold" if sig else "normal", color=tc, zorder=4)

    ax_d.set_xticks([0, 1, 2])
    ax_d.set_xticklabels(["1 core", "2 cores", "3 cores"], fontsize=6.1)
    ax_d.set_yticks(range(len(order)))
    ax_d.set_yticklabels([COHORT_SHORT[c] for c in order[::-1]], fontsize=6.0)
    ax_d.set_xlim(-0.55, 2.55)
    ax_d.set_ylim(-0.62, 5.62)
    ax_d.tick_params(length=0, pad=2.5)
    for sp in ax_d.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.55)
    ax_d.set_title("Core-count & patient wins", fontsize=7.3, loc="left", pad=6)

    # Compact horizontal colorbar neatly under Panel D
    cax_d = fig.add_axes([0.122, 0.044, 0.118, 0.0085])
    sm = mpl.cm.ScalarMappable(cmap=cmap_d, norm=norm_d)
    cb_d = fig.colorbar(sm, cax=cax_d, orientation="horizontal")
    cb_d.set_ticks([-20, 0, 20])
    cb_d.set_ticklabels(["−20%", "0", "+20%"])
    cb_d.ax.tick_params(labelsize=5.4, length=1.8, pad=1.2)
    cb_d.outline.set_linewidth(0.45)
    cax_d.set_xlabel("VB-0.5R vs Max-Cov MSE", fontsize=5.45, labelpad=1.5, color=COL_MUTED)

    # Compact bubble size legend right beside colorbar
    ax_sz = fig.add_axes([0.246, 0.025, 0.094, 0.042])
    ax_sz.set_xlim(0, 1)
    ax_sz.set_ylim(0, 1)
    ax_sz.axis("off")
    for sx, wf, lbl in [(0.15, 0.25, "25%"), (0.48, 0.50, "50%"), (0.83, 0.75, "75%")]:
        ax_sz.scatter([sx], [0.60], s=48.0 + 250.0 * wf, facecolor="#CBD5E1",
                      edgecolor="#64748B", lw=0.6)
        ax_sz.text(sx, 0.05, lbl, ha="center", va="bottom", fontsize=5.15, color=COL_MUTED)
    fig.text(0.293, 0.068, "Patient win %", ha="center", va="bottom", fontsize=5.35, color=COL_MUTED)
    fig.text(0.014, 0.318, "D", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 3 MIDDLE: Panel E — Compact 1:1 Parity Scatter (LUAD prior vs pure 0.5R)
# ---------------------------------------------------------------------------
def draw_panel_e_parity(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    df = load_csv(zf_fig, "source_data/Fig03c_learned_prior_vs_heuristic.csv")
    ax_e = fig.add_axes([0.412, 0.098, 0.200, 0.194])

    lo, hi = 0.025, 0.185
    xg = np.array([lo, hi])
    ax_e.fill_between(xg, xg * 0.90, xg * 1.10, color="#94A3B8", alpha=0.14, zorder=0, label="±10% band")
    ax_e.plot(xg, xg, color="#475569", ls="--", lw=0.9, zorder=1, label="y = x")

    label_pos = {
        "GSE278936": (0.032, 0.088, "left", "center"),
        "GSE273378": (0.082, 0.034, "center", "center"),
        "GSE210616": (0.094, 0.060, "left", "center"),
        "GSE316274": (0.086, 0.118, "center", "bottom"),
        "GSE283052": (0.149, 0.116, "center", "top"),
        "GSE307534": (0.181, 0.173, "right", "center"),
    }

    for r in df.itertuples():
        acc = r.accession
        x, y = float(r.compare_mse), float(r.adaptive_mse)
        col, mk = COHORT_STYLE[acc]
        ax_e.scatter([x], [y], s=36, color=col, marker=mk,
                     edgecolor="white", lw=0.6, zorder=5)
        lx, ly, ha, va = label_pos[acc]
        ax_e.annotate(
            COHORT_SHORT[acc],
            xy=(x, y), xytext=(lx, ly),
            ha=ha, va=va, fontsize=5.35, color=COL_INK,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.5,
                            shrinkA=1.4, shrinkB=3.4),
            zorder=4,
        )

    ax_e.text(0.042, 0.955,
              "3 cores (E2F/EMT)\nAll CIs cross y = x\nRatio 0.95–1.12",
              transform=ax_e.transAxes, ha="left", va="top",
              fontsize=5.15, color=COL_MUTED, linespacing=1.24)

    ax_e.set_xlim(lo, hi)
    ax_e.set_ylim(lo, hi)
    ax_e.set_aspect("equal", adjustable="box")
    ticks = [0.04, 0.08, 0.12, 0.16]
    ax_e.set_xticks(ticks)
    ax_e.set_yticks(ticks)
    ax_e.tick_params(labelsize=5.95)
    ax_e.xaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_e.yaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_e.set_xlabel("VirtualBiopsy (VB-0.5R) MSE", fontsize=6.7, labelpad=2.5)
    ax_e.set_ylabel("LUAD-trained prior MSE", fontsize=6.7, labelpad=2.0)
    ax_e.set_title("Trained prior vs VB-0.5R", fontsize=7.3, loc="left", pad=6)
    ax_e.legend(loc="lower right", bbox_to_anchor=(1.01, -0.01), fontsize=5.2,
                frameon=False, handlelength=1.15, handletextpad=0.3)
    fig.text(0.352, 0.318, "E", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 3 RIGHT: Panel F — Per-cohort x 4-geometry Feasibility + Slim Pooled Bar
# ---------------------------------------------------------------------------
def draw_panel_f_feasibility(fig: plt.Figure, zf_bench: zipfile.ZipFile, zf_fig: zipfile.ZipFile):
    geo = load_csv(zf_bench, "results/BENCH_GEOMETRY_COVERAGE_AND_RETENTION.csv")
    geo_w = geo[geo["layer"] == "whole"].copy()
    geo_w["anchor_pct"] = geo_w["n_anchor_feasible"] / geo_w["n_anchor_scheduled"] * 100.0
    sc_cols = ["FIXED_CIRCULAR_CORE", "FIXED_STRIP", "FIXED_TWO_CORES", "FIXED_THREE_CORES"]
    piv = geo_w.pivot(index="accession", columns="scenario", values="anchor_pct")[sc_cols]
    # Sort descending by 3-core anchor-level feasibility
    piv = piv.sort_values("FIXED_THREE_CORES", ascending=True)  # y=0 bottom, y=5 top

    ax_f1 = fig.add_axes([0.742, 0.160, 0.232, 0.132])
    ys = np.arange(len(piv))

    geom_specs = [
        ("FIXED_CIRCULAR_CORE", "1 core", "o", "#94A3B8", 22, 3),
        ("FIXED_STRIP", "Strip", "s", "#E69F00", 20, 4),
        ("FIXED_TWO_CORES", "2 cores", "^", "#009E73", 23, 5),
        ("FIXED_THREE_CORES", "3 cores", "D", COL_05R, 26, 6),
    ]

    for yi, (acc, row) in enumerate(piv.iterrows()):
        vmin, vmax = float(row.min()), float(row.max())
        ax_f1.plot([vmin, vmax], [yi, yi], color="#CBD5E1", lw=1.1, zorder=1)
        v3 = float(row["FIXED_THREE_CORES"])
        # Uniformly place every 3-core % cleanly to the left of the blue diamond
        ax_f1.text(v3 - 3.6, yi, f"{v3:.0f}%", ha="right", va="center",
                   fontsize=5.2, fontweight="bold", color=COL_05R)

    for col_k, lbl, mk, col, sz, zo in geom_specs:
        ax_f1.scatter(piv[col_k].to_numpy(dtype=float), ys, s=sz, marker=mk,
                      color=col, edgecolor="white", lw=0.45, label=lbl, zorder=zo)

    ax_f1.set_yticks(ys)
    ax_f1.set_yticklabels([COHORT_SHORT[a] for a in piv.index], fontsize=5.9)
    ax_f1.set_xlim(-12.0, 92.0)
    ax_f1.set_xticks([0, 25, 50, 75])
    ax_f1.set_xticklabels(["0%", "25%", "50%", "75%"], fontsize=5.8)
    ax_f1.xaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_f1.set_title("Anchor feasibility by cohort", fontsize=7.3, loc="left", pad=15)
    ax_f1.legend(loc="lower left", bbox_to_anchor=(-0.06, 1.00), ncol=4,
                 fontsize=5.15, handletextpad=0.1, columnspacing=0.45, frameon=False)

    # Slim 3-row pooled stacked bar below dot-track
    df_p = load_csv(zf_fig, "source_data/Fig03d_historical_anchors_by_core_count.csv")
    df_p = df_p.sort_values("operation", ascending=False).reset_index(drop=True)  # 3c bottom, 1c top
    ax_f2 = fig.add_axes([0.742, 0.068, 0.232, 0.056])
    yp = np.arange(len(df_p))
    ps = df_p["strict"].to_numpy(dtype=float) / df_p["scheduled"].to_numpy(dtype=float) * 100.0
    pf = df_p["fallback"].to_numpy(dtype=float) / df_p["scheduled"].to_numpy(dtype=float) * 100.0
    pi = df_p["infeasible"].to_numpy(dtype=float) / df_p["scheduled"].to_numpy(dtype=float) * 100.0

    ax_f2.barh(yp, ps, height=0.62, color=COL_05R, edgecolor="white", lw=0.45, label="Comparable")
    ax_f2.barh(yp, pf, left=ps, height=0.62, color="#7BAFD4", edgecolor="white", lw=0.45, label="Fallback")
    ax_f2.barh(yp, pi, left=ps + pf, height=0.62, color="#DCE3EA", edgecolor="white", lw=0.45, label="Infeasible")
    for i in range(len(df_p)):
        ax_f2.text(ps[i] / 2.0, yp[i], f"{ps[i]:.0f}%", ha="center", va="center",
                   fontsize=5.0, fontweight="bold", color="white")
        ax_f2.text(ps[i] + pf[i] + pi[i] / 2.0, yp[i], f"{pi[i]:.0f}%", ha="center", va="center",
                   fontsize=5.0, color="#334155")

    ax_f2.set_yticks(yp)
    ax_f2.set_yticklabels([f"{int(op)}c" for op in df_p["operation"]], fontsize=5.8)
    ax_f2.set_xlim(0.0, 100.0)
    ax_f2.set_xticks([0, 50, 100])
    ax_f2.set_xticklabels(["0%", "50%", "100%"], fontsize=5.7)
    ax_f2.set_xlabel("Pooled (n = 15,872/core)", fontsize=6.0, labelpad=1.5)
    ax_f2.legend(loc="lower left", bbox_to_anchor=(-0.03, 0.99), ncol=3,
                 fontsize=5.05, handlelength=0.75, handletextpad=0.25, columnspacing=0.6, frameon=False)
    fig.text(0.648, 0.318, "F", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    with zipfile.ZipFile(BENCH_ZIP) as zf_bench:
        agg = load_csv(zf_bench, "results/BENCH_AGGREGATE.csv")
        s_hall = agg[
            (agg["layer"] == "whole") &
            (agg["budget"] == "FULL") &
            (agg["support"] == "COMMON_STRICT") &
            (agg["signature"].str.startswith("HALLMARK_")) &
            (~agg["signature"].str.contains("LEGACY")) &
            (agg["signature"] != "HALLMARK_MYC_TARGETS_V1") &
            (agg["comparator"] == "Spatially balanced sampling")
        ].copy()
        rnd = s_hall[s_hall["method"] == "Random-feasible"].set_index(["accession", "scenario", "signature"])["method_mse"]
        s_hall["pct_vs_rand"] = (
            s_hall["method_mse"] / s_hall.set_index(["accession", "scenario", "signature"]).index.map(rnd) - 1.0
        ) * 100.0

        fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
        with zipfile.ZipFile(FIG_ZIP) as zf_fig:
            draw_panel_a(fig, zf_fig)
            draw_panel_b_scorecard(fig, s_hall)
            draw_panel_c_beeswarm(fig, s_hall)
            draw_panel_d_bubbles(fig, zf_fig)
            draw_panel_e_parity(fig, zf_fig)
            draw_panel_f_feasibility(fig, zf_bench, zf_fig)

    stem = "Fig03_final"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
