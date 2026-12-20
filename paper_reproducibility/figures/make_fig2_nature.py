"""Redesigned Nature-grade Figure 2 for VirtualBiopsy (Fig02_final, LUAD-centered).

Spatial heterogeneity drives molecular sampling error across lung adenocarcinoma
and pan-cancer Visium cohorts:
- Row 1 (a): 4 coupled subpanels — real official Stage I LUAD H&E histology
  (GSM8427428, Steiner GSE273378), sub-pixel registered Observed EMT map
  (189/189 exact weights), Depth-permuted EMT map (shuffled within 10 UMI depth
  deciles), and real empirical spatial semivariogram gamma(d) from all 2,401 spots.
- Row 2-3 Left (b): 49 Hallmark x 6 cohort SIR heatmap on sequential log10 scale
  (YlGnBu; cream = stable, navy = unstable) with crisp LUAD group bracket.
- Row 2-3 Right (c, d, e): 3 distinct non-forest visualizations:
    c: 6x6 cross-cohort Spearman rank correlation lower-triangle heatmap
    d: Log-scale paired dumbbell drop (Observed -> Depth-permuted MSE) across
       all 3 LUAD cohorts (Peng, Steiner, CMC) + TNBC and CRC (10x-56x drop)
    e: Paired vertical bar chart (Circle / Strip ratio for E2F & EMT with 95% CIs
       above dashed Strip = 1.0 baseline) across Peng, Steiner, CMC + TNBC and CRC.
Zero horizontal forest plots. Zero internal workflow/audit/AI jargon.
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
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
VB1_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VB1_VIRTUALBIOPSY_REVIEW.zip"
VB2A_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VB2A_VIRTUALBIOPSY_SPATIAL_MODEL_REVIEW.zip"
HE_DIR = Path(os.environ.get("VB_HE_DIR", "data/he_assets"))
FIG_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_H_MM = 226.0

# Locked Nature palette (consistent with Fig01_final)
COL_05R = "#0072B2"       # Deep ocean blue (observed / E2F)
COL_STRIP = "#D55E00"     # Warm terracotta (EMT dumbbell)
COL_SINGLE = "#009E73"    # Sage emerald (EMT circle/strip bar)
COL_RAND = "#8C96A0"      # Neutral gray (permuted / null)
COL_INK = "#111111"
COL_MUTED = "#525C66"
COL_GRID = "#E6E9ED"
COL_LUAD = "#0072B2"      # Subtle LUAD group accent

COHORT_ORDER = [
    "GSE307534",
    "GSE273378",
    "GSE316274",
    "GSE210616",
    "GSE283052",
    "GSE278936",
]
COHORT_SHORT = {
    "GSE307534": "Peng (LUAD)",
    "GSE273378": "Steiner (LUAD)",
    "GSE316274": "CMC (LUAD)",
    "GSE210616": "TNBC",
    "GSE283052": "CRC",
    "GSE278936": "Prostate",
}
D_E_ORDER = ["GSE307534", "GSE273378", "GSE316274", "GSE210616", "GSE283052"]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.4,
    "axes.titlesize": 8.0,
    "axes.titleweight": "normal",
    "axes.labelsize": 7.6,
    "axes.labelcolor": COL_INK,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": COL_INK,
    "ytick.color": COL_INK,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 6.6,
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


def clean_pathway(sig: str) -> str:
    s = sig.replace("HALLMARK_", "")
    mapping = {
        "E2F_TARGETS": "E2F targets",
        "EPITHELIAL_MESENCHYMAL_TRANSITION": "EMT",
        "G2M_CHECKPOINT": "G2M checkpoint",
        "IL2_STAT5_SIGNALING": "IL2–STAT5",
        "IL6_JAK_STAT3_SIGNALING": "IL6–JAK–STAT3",
        "KRAS_SIGNALING_DN": "KRAS down",
        "KRAS_SIGNALING_UP": "KRAS up",
        "MTORC1_SIGNALING": "mTORC1",
        "MYC_TARGETS_V1": "MYC targets v1",
        "MYC_TARGETS_V2": "MYC targets v2",
        "PI3K_AKT_MTOR_SIGNALING": "PI3K–AKT–mTOR",
        "TGF_BETA_SIGNALING": "TGF-β",
        "TNFA_SIGNALING_VIA_NFKB": "TNFα–NFκB",
        "UNFOLDED_PROTEIN_RESPONSE": "UPR",
        "UV_RESPONSE_DN": "UV response dn",
        "UV_RESPONSE_UP": "UV response up",
        "WNT_BETA_CATENIN_SIGNALING": "Wnt–β-catenin",
        "REACTIVE_OXYGEN_SPECIES_PATHWAY": "ROS pathway",
        "DNA_REPAIR": "DNA repair",
        "OXIDATIVE_PHOSPHORYLATION": "OxPhos",
        "INTERFERON_ALPHA_RESPONSE": "IFN-α response",
        "INTERFERON_GAMMA_RESPONSE": "IFN-γ response",
        "ESTROGEN_RESPONSE_EARLY": "Estrogen early",
        "ESTROGEN_RESPONSE_LATE": "Estrogen late",
        "CHOLESTEROL_HOMEOSTASIS": "Cholesterol",
        "BILE_ACID_METABOLISM": "Bile acid met.",
        "FATTY_ACID_METABOLISM": "Fatty acid met.",
        "HEME_METABOLISM": "Heme met.",
        "XENOBIOTIC_METABOLISM": "Xenobiotic met.",
        "INFLAMMATORY_RESPONSE": "Inflammatory",
        "ALLOGRAFT_REJECTION": "Allograft rej.",
        "ANDROGEN_RESPONSE": "Androgen resp.",
        "MITOTIC_SPINDLE": "Mitotic spindle",
        "PROTEIN_SECRETION": "Protein secr.",
        "PANCREAS_BETA_CELLS": "Beta cells",
        "APICAL_JUNCTION": "Apical junction",
        "APICAL_SURFACE": "Apical surface",
        "P53_PATHWAY": "p53 pathway",
        "HEDGEHOG_SIGNALING": "Hedgehog",
        "NOTCH_SIGNALING": "Notch",
    }
    if s in mapping:
        return mapping[s]
    return s.replace("_", " ").capitalize()


def draw_pixel_scalebar(ax: plt.Axes, x0: float, x1: float, y0: float, y1: float,
                        px_len: float, label: str, pad_x: float = 0.052, pad_y: float = 0.058,
                        pill: bool = True):
    w = x1 - x0
    h = y0 - y1
    bx0 = x0 + pad_x * w
    bx1 = bx0 + px_len
    by = y0 - pad_y * h
    if pill:
        pill_px = 0.025 * w
        ax.add_patch(FancyBboxPatch(
            (bx0 - pill_px, by - 0.068 * h),
            (bx1 - bx0) + 2 * pill_px,
            0.106 * h,
            boxstyle="round,pad=0.0,rounding_size=" + str(0.015 * h),
            facecolor="white", edgecolor="none", alpha=0.88, zorder=11,
        ))
    ax.plot([bx0, bx1], [by, by], color=COL_INK, lw=1.7, solid_capstyle="butt", zorder=12)
    ax.text((bx0 + bx1) / 2.0, by - 0.018 * h, label,
            ha="center", va="bottom", fontsize=6.35, fontweight="bold", color=COL_INK, zorder=12)


# ---------------------------------------------------------------------------
# ROW 1: Panel a — Stage I LUAD H&E + Observed EMT + Depth-permuted EMT + Variogram
# ---------------------------------------------------------------------------
def draw_panel_a(fig: plt.Figure):
    he_img = Image.open(HE_DIR / "GSM8427428_hires.png").convert("RGB")
    he_arr = np.asarray(he_img)
    sf = json.loads((HE_DIR / "GSM8427428_scalefactors.json").read_text(encoding="utf-8"))
    hires_s = float(sf["tissue_hires_scalef"])

    m_luad = pd.read_csv(HE_DIR / "GSM8427428_luad_map.csv")
    assert len(m_luad) == 2401

    px_x = m_luad["pxl_x_hires"].to_numpy(dtype=float)
    px_y = m_luad["pxl_y_hires"].to_numpy(dtype=float)

    # Exact px/mm from affine fit to Visium lattice (100 um center-to-center)
    x_nom = m_luad["array_col"].to_numpy(dtype=float) * 0.05
    y_nom = m_luad["array_row"].to_numpy(dtype=float) * (0.05 * math.sqrt(3.0))
    X = np.c_[x_nom, y_nom, np.ones(len(m_luad))]
    cx, *_ = np.linalg.lstsq(X, px_x, rcond=None)
    cy, *_ = np.linalg.lstsq(X, px_y, rcond=None)
    resid = np.hypot(X @ cx - px_x, X @ cy - px_y)
    assert resid.max() < 0.5, f"Registration residual too large: {resid.max()}"
    px_per_mm = 0.5 * (math.hypot(cx[0], cy[0]) + math.hypot(cx[1], cy[1]))

    # Tight square crop around main tissue body (p0..p99.8 excludes 1 stray air-bubble spot
    # at x=1759 px, 152 px outside tissue; all 2,401 spots remain in the variogram)
    pad_px = 58.0
    x_lo_t = float(px_x.min())
    x_hi_t = float(np.percentile(px_x, 99.9))
    y_lo_t = float(px_y.min())
    y_hi_t = float(px_y.max())
    cx0, cx1 = max(0.0, x_lo_t - pad_px), min(float(he_arr.shape[1]), x_hi_t + pad_px)
    cy0, cy1 = max(0.0, y_lo_t - pad_px), min(float(he_arr.shape[0]), y_hi_t + pad_px)
    span = max(cx1 - cx0, cy1 - cy0)
    mid_x, mid_y = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    bx0, bx1 = mid_x - span / 2.0, mid_x + span / 2.0
    by0, by1 = mid_y + span / 2.0, mid_y - span / 2.0  # y0 > y1 for origin='upper'

    y_r1 = 0.764
    h_r1 = 0.176
    w_img = 0.194
    ax_a1 = fig.add_axes([0.036, y_r1, w_img, h_r1])
    ax_a2 = fig.add_axes([0.242, y_r1, w_img, h_r1])
    ax_a3 = fig.add_axes([0.448, y_r1, w_img, h_r1])
    ax_a4 = fig.add_axes([0.728, y_r1 + 0.008, 0.240, h_r1 - 0.016])

    # a1: Official Stage I LUAD H&E histology
    ax_a1.imshow(he_arr, origin="upper")
    ax_a1.set_xlim(bx0, bx1)
    ax_a1.set_ylim(by0, by1)
    ax_a1.set_aspect("equal")
    ax_a1.set_xticks([])
    ax_a1.set_yticks([])
    for sp in ax_a1.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.75)
    draw_pixel_scalebar(ax_a1, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm", pill=True)
    ax_a1.set_title("LUAD H&E (GSM8427428)", fontsize=7.45, pad=5)

    # a2 & a3: Registered Observed vs Depth-permuted EMT expression
    obs_v = m_luad["EMT_obs"].to_numpy(dtype=float)
    perm_v = m_luad["EMT_perm"].to_numpy(dtype=float)
    vmin_e = float(np.nanpercentile(obs_v, 1))
    vmax_e = float(np.nanpercentile(obs_v, 99))
    cmap_e = "magma_r"
    for ax_m, vals, t_lbl in [
        (ax_a2, obs_v, "Observed EMT"),
        (ax_a3, perm_v, "Depth-permuted EMT"),
    ]:
        ax_m.set_facecolor("#F8FAFC")
        sc = ax_m.scatter(px_x, px_y, c=vals,
                          cmap=cmap_e, vmin=vmin_e, vmax=vmax_e, s=3.2,
                          marker="o", linewidths=0, rasterized=True, zorder=2)
        ax_m.set_xlim(bx0, bx1)
        ax_m.set_ylim(by0, by1)
        ax_m.set_aspect("equal")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.75)
        draw_pixel_scalebar(ax_m, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm", pill=True)
        ax_m.set_title(t_lbl, fontsize=7.45, pad=5)

    # Shared compact horizontal colorbar neatly under a2-a3
    cax_a = fig.add_axes([0.300, 0.739, 0.285, 0.010])
    cb_a = fig.colorbar(sc, cax=cax_a, orientation="horizontal")
    cb_a.ax.tick_params(labelsize=6.35, length=2, pad=1.5)
    cb_a.outline.set_linewidth(0.5)
    cax_a.set_xlabel("Spot EMT score (Stage I LUAD, n = 2,401 spots)", fontsize=6.55, labelpad=2)

    # a4: Real empirical spatial semivariogram gamma(d)
    xy_mm = m_luad[["x_mm", "y_mm"]].to_numpy(dtype=float)
    dists = pdist(xy_mm)
    sq_obs = 0.5 * pdist(obs_v[:, None], metric="sqeuclidean")
    sq_perm = 0.5 * pdist(perm_v[:, None], metric="sqeuclidean")

    edges = np.array([0.08, 0.25, 0.45, 0.65, 0.90, 1.20, 1.55, 1.95, 2.40, 2.90, 3.40])
    centers, g_obs, g_perm = [], [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        sel = (dists >= e0) & (dists < e1)
        if sel.sum() >= 100:
            centers.append(float(dists[sel].mean()))
            g_obs.append(float(sq_obs[sel].mean()))
            g_perm.append(float(sq_perm[sel].mean()))

    tot_var = float(np.var(obs_v))
    ax_a4.axhline(tot_var, color="#CBD5E1", ls=":", lw=0.9, zorder=1)
    ax_a4.text(0.10, tot_var + 0.14, "Total variance", ha="left", va="bottom",
               fontsize=6.1, color=COL_MUTED)
    ax_a4.plot(centers, g_perm, color=COL_RAND, ls="--", lw=1.2, marker="o",
               markersize=3.6, markerfacecolor="white", markeredgewidth=0.9,
               label="Permuted", zorder=3)
    ax_a4.plot(centers, g_obs, color=COL_05R, ls="-", lw=1.5, marker="o",
               markersize=3.8, markerfacecolor=COL_05R, markeredgecolor="white",
               markeredgewidth=0.4, label="Observed", zorder=4)
    ax_a4.fill_between(centers, g_obs, g_perm,
                       where=(np.array(g_perm) > np.array(g_obs)),
                       color=COL_05R, alpha=0.10, zorder=1)

    ax_a4.set_xlim(0.0, 3.35)
    ax_a4.set_ylim(0.0, max(max(g_obs), max(g_perm)) * 1.18)
    ax_a4.set_xticks([0, 1, 2, 3])
    ax_a4.tick_params(labelsize=6.7)
    ax_a4.xaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_a4.yaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_a4.set_xlabel("Pairwise distance (mm)", fontsize=7.3, labelpad=2.5)
    ax_a4.set_ylabel(r"Semivariance $\gamma(d)$", fontsize=7.3, labelpad=2.5)
    ax_a4.set_title("Spatial autocorrelation (EMT)", fontsize=7.55, pad=5)
    ax_a4.legend(loc="lower right", fontsize=6.4, handlelength=1.4, frameon=False)

    fig.text(0.014, 0.958, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)
    fig.add_artist(Line2D([0.660, 0.660], [0.756, 0.952], color="#E2E8F0", lw=0.75, transform=fig.transFigure))


# ---------------------------------------------------------------------------
# ROW 2-3 LEFT: Panel b — Vibrant Sequential 49-Hallmark SIR Heatmap
# ---------------------------------------------------------------------------
def draw_panel_b_heatmap(fig: plt.Figure, zf_fig: zipfile.ZipFile) -> pd.DataFrame:
    sir_df = load_csv(zf_fig, "source_data/Fig02a_all_program_sir.csv")
    sir_df = sir_df[sir_df["signature"] != "HALLMARK_MYC_TARGETS_V1"].copy()
    pv = sir_df.pivot(index="signature", columns="accession", values="baseline_SIR").reindex(columns=COHORT_ORDER)
    rk = pv.rank(axis=0, method="average", na_option="keep")
    pv = pv.loc[rk.median(axis=1).sort_values(kind="stable").index]

    log_vals = np.log10(pv.to_numpy(dtype=float))
    cmap = mpl.colormaps["YlGnBu"].copy()
    cmap.set_bad("#E5E7EB")

    vmin_s = math.log10(0.025)
    vmax_s = math.log10(0.85)

    ax_b = fig.add_axes([0.190, 0.084, 0.300, 0.528])
    im = ax_b.imshow(log_vals, aspect="auto", interpolation="nearest",
                     cmap=cmap, vmin=vmin_s, vmax=vmax_s)
    ax_b.set_xticks(range(len(COHORT_ORDER)))
    ax_b.set_xticklabels([COHORT_SHORT[c] for c in COHORT_ORDER], fontsize=6.4, rotation=32, ha="right")
    ax_b.set_yticks(range(len(pv.index)))
    ax_b.set_yticklabels([clean_pathway(s) for s in pv.index], fontsize=6.15)
    ax_b.tick_params(axis="y", length=0, pad=2.5)
    ax_b.tick_params(axis="x", length=2.0, pad=2)
    # Subtle vertical divider separating the 3 LUAD cohorts from other cancers
    ax_b.axvline(2.5, color="white", lw=1.4, zorder=4)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.55)

    # Horizontal sequential colorbar neatly above heatmap
    cax_b = fig.add_axes([0.190, 0.628, 0.300, 0.011])
    cb_b = fig.colorbar(im, cax=cax_b, orientation="horizontal")
    tick_sirs = [0.03, 0.1, 0.3, 0.8]
    cb_b.set_ticks([math.log10(t) for t in tick_sirs])
    cb_b.set_ticklabels([str(t) for t in tick_sirs])
    cb_b.ax.tick_params(labelsize=6.45, length=2, pad=1.5)
    cb_b.outline.set_linewidth(0.5)
    cax_b.xaxis.set_ticks_position("top")
    cax_b.set_title("Sampling instability ratio, SIR  (lower = stable)", fontsize=7.4, pad=11, loc="left")

    fig.text(0.014, 0.674, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)
    return pv


# ---------------------------------------------------------------------------
# ROW 2-3 RIGHT TOP: Panel c — 6x6 Cross-Cohort Spearman Rank Triangle
# ---------------------------------------------------------------------------
def draw_panel_c_corr(fig: plt.Figure, pv: pd.DataFrame):
    n = len(COHORT_ORDER)
    corr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            corr[i, j] = spearmanr(pv.iloc[:, i], pv.iloc[:, j], nan_policy="omit").statistic

    off = corr[np.triu_indices(n, 1)]
    med_rho = float(np.median(off))

    disp = np.ma.masked_where(np.triu(np.ones_like(corr, dtype=bool), k=0), corr.copy())
    cmap_c = mpl.colormaps["RdBu_r"].copy()
    cmap_c.set_bad("white")

    ax_c = fig.add_axes([0.648, 0.530, 0.254, 0.126])
    im = ax_c.imshow(disp, cmap=cmap_c, vmin=-0.55, vmax=0.55, aspect="auto")

    labels = [COHORT_SHORT[c] for c in COHORT_ORDER]
    for i in range(1, n):
        for j in range(i):
            val = corr[i, j]
            tc = "white" if abs(val) > 0.34 else COL_INK
            ax_c.text(j, i, f"{val:+.2f}", ha="center", va="center",
                      fontsize=6.0, fontweight="bold" if abs(val) >= 0.30 else "normal", color=tc)
            ax_c.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", lw=0.9))

    ax_c.set_xticks(range(n - 1))
    ax_c.set_xticklabels(labels[:-1], fontsize=6.15, rotation=28, ha="right", color=COL_INK)
    ax_c.set_yticks(range(1, n))
    ax_c.set_yticklabels(labels[1:], fontsize=6.25, color=COL_INK)

    ax_c.set_xlim(-0.5, n - 1.5)
    ax_c.set_ylim(n - 0.5, 0.5)
    ax_c.tick_params(length=0, pad=2.5)
    for sp in ax_c.spines.values():
        sp.set_visible(False)

    # Compact vertical colorbar to right of triangle
    cax_c = fig.add_axes([0.918, 0.536, 0.0125, 0.114])
    cb_c = fig.colorbar(im, cax=cax_c)
    cb_c.set_ticks([-0.5, 0.0, 0.5])
    cb_c.ax.tick_params(labelsize=6.3, length=2, pad=1.5)
    cb_c.outline.set_linewidth(0.5)
    cb_c.set_label(r"Spearman $\rho$", fontsize=6.75, labelpad=2)

    # Summary callout inside empty upper-right whitespace
    ax_c.text(4.36, 1.45, f"Median ρ = {med_rho:.2f}\nRange {off.min():.2f} to +{off.max():.2f}",
              ha="right", va="center", fontsize=6.4, color=COL_MUTED, linespacing=1.28)

    ax_c.set_title("Cross-cohort SIR rank correlation", fontsize=7.95, loc="left", pad=6)
    fig.text(0.546, 0.674, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# Build unified 5-cohort tables (3 LUAD + TNBC + CRC) from archive CSVs
# ---------------------------------------------------------------------------
def build_panel_d_df(zf_vb1: zipfile.ZipFile, zf_fig: zipfile.ZipFile) -> pd.DataFrame:
    vb1 = load_csv(zf_vb1, "summaries/VB1_COHORT_PAIRED_COMPARE.csv")
    vb1_sub = vb1[(vb1["layer"] == "whole") &
                  (vb1["alternative"] == "depthmatched_permuted_one") &
                  (vb1["signature"].isin(["HALLMARK_E2F", "HALLMARK_EMT"]))].copy()
    vb1_sub = vb1_sub.rename(columns={"base_mse": "mse_obs", "alternative_mse": "mse_perm"})
    vb1_sub = vb1_sub[["accession", "signature", "n_patients", "mse_obs", "mse_perm"]]

    tc = load_csv(zf_fig, "source_data/Fig02c_cohort_ratios.csv")
    tc_sub = tc.rename(columns={"n_patients_all": "n_patients", "mse_A": "mse_obs", "mse_B": "mse_perm"})
    tc_sub = tc_sub[["accession", "signature", "n_patients", "mse_obs", "mse_perm"]]

    all_df = pd.concat([vb1_sub, tc_sub], ignore_index=True)
    return all_df


def build_panel_e_df(zf_vb2a: zipfile.ZipFile, zf_fig: zipfile.ZipFile) -> pd.DataFrame:
    vb2 = load_csv(zf_vb2a, "results/edge_cohort_summary.csv")
    vb2_sub = vb2[(vb2["layer"] == "whole") &
                  (vb2["phase"] == "B_joint_edge_coverage") &
                  (vb2["comparison"] == "circle") &
                  (vb2["signature"].isin(["HALLMARK_E2F", "HALLMARK_EMT"]))].copy()
    vb2_sub = vb2_sub.rename(columns={
        "eligible_patients": "n_patients",
        "ratio_paired_mean": "mse_ratio",
        "lower_pct": "ci_lo",
        "upper_pct": "ci_hi",
    })
    vb2_sub = vb2_sub[["accession", "signature", "n_patients", "mse_ratio", "ci_lo", "ci_hi"]]

    td = load_csv(zf_fig, "source_data/Fig02d_cohort_ratios.csv")
    td_sub = td.rename(columns={
        "n_patients_paired": "n_patients",
        "mse_ratio_ci_low": "ci_lo",
        "mse_ratio_ci_high": "ci_hi",
    })
    td_sub = td_sub[["accession", "signature", "n_patients", "mse_ratio", "ci_lo", "ci_hi"]]

    return pd.concat([vb2_sub, td_sub], ignore_index=True)


# ---------------------------------------------------------------------------
# ROW 2-3 RIGHT MIDDLE: Panel d — Log-Scale Paired Dumbbell Drop (5 cohorts)
# ---------------------------------------------------------------------------
def draw_panel_d_dumbbell(fig: plt.Figure, d_df: pd.DataFrame):
    ax_d = fig.add_axes([0.678, 0.282, 0.284, 0.154])

    # Top to bottom: Peng, Steiner, CMC | dashed divider | TNBC, CRC (each E2F then EMT)
    rows = []
    y_pos = 9.0
    for idx_c, acc in enumerate(D_E_ORDER):
        for sig in ["HALLMARK_E2F", "HALLMARK_EMT"]:
            rec = d_df[(d_df["accession"] == acc) & (d_df["signature"] == sig)].iloc[0]
            rows.append((y_pos, acc, sig, float(rec.mse_obs), float(rec.mse_perm)))
            y_pos -= 0.90 if sig == "HALLMARK_E2F" else 1.15
        if acc == "GSE316274":
            y_div = y_pos + 0.56
            y_pos -= 0.22  # subtle extra gap between LUAD and other cancers

    y_vals = [r[0] for r in rows]
    for y, acc, sig, m_obs, m_perm in rows:
        amp = m_obs / m_perm
        col = COL_05R if "E2F" in sig else COL_STRIP
        ax_d.annotate(
            "", xy=(m_perm * 1.18, y), xytext=(m_obs * 0.88, y),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.26",
                            color=col, lw=1.15, alpha=0.82),
            zorder=2,
        )
        ax_d.scatter([m_obs], [y], s=23, color=col, edgecolor="white", lw=0.45, zorder=4)
        ax_d.scatter([m_perm], [y], s=20, facecolor="white", edgecolor=COL_RAND, lw=1.0, zorder=4)
        ax_d.text(m_obs * 1.24, y, f"{amp:.0f}×", ha="left", va="center",
                  fontsize=6.25, fontweight="bold", color=col)

    ax_d.axhline(y_div, color="#CBD5E1", ls="--", lw=0.75, zorder=1)

    ax_d.set_xscale("log")
    ax_d.set_xlim(0.0016, 4.9)
    ticks = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    ax_d.set_xticks(ticks)
    ax_d.xaxis.set_major_formatter(mpl.ticker.FixedFormatter(["0.003", "0.01", "0.03", "0.1", "0.3", "1", "3"]))
    ax_d.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_d.tick_params(axis="x", which="major", labelsize=6.45)
    ax_d.tick_params(axis="x", which="minor", length=0)

    ax_d.set_yticks(y_vals)
    y_labels = [f"{COHORT_SHORT[acc]} {'E2F' if 'E2F' in sig else 'EMT'}" for _, acc, sig, _, _ in rows]
    ax_d.set_yticklabels(y_labels, fontsize=6.15, color=COL_INK)
    ax_d.set_ylim(min(y_vals) - 0.62, max(y_vals) + 0.62)
    ax_d.xaxis.grid(True, color=COL_GRID, lw=0.55, zorder=0)
    ax_d.set_xlabel("Strip sampling MSE (log scale)", fontsize=7.25, labelpad=2.5)
    ax_d.set_title("Spatial contiguity error drop", fontsize=7.95, loc="left", pad=16)
    ax_d.legend(handles=[
        Line2D([0], [0], marker="o", linestyle="", markersize=4.4, color=COL_05R, label="E2F obs."),
        Line2D([0], [0], marker="o", linestyle="", markersize=4.4, color=COL_STRIP, label="EMT obs."),
        Line2D([0], [0], marker="o", linestyle="", markersize=4.0,
               markerfacecolor="white", markeredgecolor=COL_RAND, lw=1.0, label="Permuted"),
    ], loc="lower left", bbox_to_anchor=(-0.01, 1.00), ncol=3, fontsize=6.15,
        handletextpad=0.25, columnspacing=0.85, frameon=False)
    fig.text(0.546, 0.456, "D", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 2-3 RIGHT BOTTOM: Panel e — Paired Vertical Bar Chart (5 cohorts)
# ---------------------------------------------------------------------------
def draw_panel_e_bars(fig: plt.Figure, e_df: pd.DataFrame):
    ax_e = fig.add_axes([0.655, 0.078, 0.307, 0.118])

    xs = np.array([0.0, 1.18, 2.38, 3.68, 4.76], dtype=float)
    w = 0.38

    ax_e.axhline(0.0, color="#64748B", lw=0.75, zorder=1)

    for xi, acc in zip(xs, D_E_ORDER):
        pair_info = []
        for offset, sig, col in [(-w * 0.52, "HALLMARK_E2F", COL_05R), (w * 0.52, "HALLMARK_EMT", COL_SINGLE)]:
            rec = e_df[(e_df["accession"] == acc) & (e_df["signature"] == sig)].iloc[0]
            exc = (float(rec.mse_ratio) - 1.0) * 100.0
            elo = exc - (float(rec.ci_lo) - 1.0) * 100.0
            ehi = (float(rec.ci_hi) - 1.0) * 100.0 - exc
            ax_e.bar(xi + offset, exc, width=w * 0.94, color=col, alpha=0.88, edgecolor="none", zorder=2)
            ax_e.errorbar(xi + offset, exc, yerr=[[elo], [ehi]], fmt="none",
                          ecolor=COL_INK, elinewidth=0.85, capsize=2.0, capthick=0.8, zorder=4)
            pair_info.append((xi + offset, exc + ehi, f"+{exc:.0f}%", col))

        # Clean label placement with subtle vertical stagger if top whiskers are close
        (x0, y0, t0, c0), (x1, y1, t1, c1) = pair_info
        pad_base = 5.5
        if abs(y0 - y1) < 16.0:
            if y0 <= y1:
                y0_t, y1_t = y0 + pad_base, y1 + pad_base + 12.0
            else:
                y0_t, y1_t = y0 + pad_base + 12.0, y1 + pad_base
        else:
            y0_t, y1_t = y0 + pad_base, y1 + pad_base
        ax_e.text(x0, y0_t, t0, ha="center", va="bottom", fontsize=5.65, fontweight="bold", color=c0)
        ax_e.text(x1, y1_t, t1, ha="center", va="bottom", fontsize=5.65, fontweight="bold", color=c1)

    # Vertical dashed separator between LUAD and other cancers
    x_sep = 0.5 * (xs[2] + xs[3])
    ax_e.axvline(x_sep, color="#CBD5E1", ls="--", lw=0.75, zorder=1)

    x_labels = []
    for acc in D_E_ORDER:
        n_p = int(e_df[e_df["accession"] == acc]["n_patients"].iloc[0])
        lbl = COHORT_SHORT[acc]
        if lbl.endswith(" (LUAD)"):
            name_only = lbl.replace(" (LUAD)", "")
            x_labels.append(f"{name_only}\n(LUAD)\nn = {n_p}")
        else:
            x_labels.append(f"{lbl}\nn = {n_p}")
    ax_e.set_xticks(xs)
    ax_e.set_xticklabels(x_labels, fontsize=6.0, linespacing=1.18, color=COL_INK)

    ax_e.set_xlim(-0.58, xs[-1] + 0.52)
    ax_e.set_ylim(0.0, 205.0)
    ax_e.set_yticks([0.0, 50.0, 100.0, 150.0, 200.0])
    ax_e.set_yticklabels(["0%", "+50%", "+100%", "+150%", "+200%"])
    ax_e.tick_params(axis="y", labelsize=6.35)
    ax_e.yaxis.grid(True, color=COL_GRID, lw=0.55, zorder=0)
    ax_e.set_ylabel("Excess MSE vs strip (%)", fontsize=7.2, labelpad=2.5)
    ax_e.set_title("Circle vs equal-area strip error", fontsize=7.95, loc="left", pad=15)
    ax_e.legend(handles=[
        Rectangle((0, 0), 1, 1, facecolor=COL_05R, alpha=0.88, edgecolor="none", label="E2F"),
        Rectangle((0, 0), 1, 1, facecolor=COL_SINGLE, alpha=0.88, edgecolor="none", label="EMT"),
    ], loc="lower left", bbox_to_anchor=(-0.01, 1.00), ncol=2,
        fontsize=6.3, handlelength=0.95, columnspacing=1.0, frameon=False)

    # Compact equal-area physical geometry icon in upper-right open space of Panel E
    ax_ico = fig.add_axes([0.858, 0.162, 0.098, 0.032])
    ax_ico.set_xlim(0.0, 1.0)
    ax_ico.set_ylim(0.0, 0.42)
    ax_ico.set_aspect("equal")
    ax_ico.axis("off")
    # Small circle (r=0.072, area = pi * 0.072^2 = 0.0163) vs equal-area strip (0.272 x 0.060 = 0.0163)
    ax_ico.add_patch(Circle((0.18, 0.14), radius=0.072, facecolor="#E2E8F0", edgecolor=COL_INK, lw=0.75))
    ax_ico.text(0.39, 0.14, "vs", ha="center", va="center", fontsize=5.6, color=COL_MUTED)
    ax_ico.add_patch(Rectangle((0.52, 0.11), 0.272, 0.060, facecolor="#E2E8F0", edgecolor=COL_INK, lw=0.75))
    ax_ico.text(0.49, 0.29, "Same area:\ncircle vs strip", ha="center", va="bottom",
                fontsize=5.2, color=COL_MUTED, linespacing=1.08)

    fig.text(0.546, 0.214, "E", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FIG_ZIP) as zf_fig, \
         zipfile.ZipFile(VB1_ZIP) as zf_vb1, \
         zipfile.ZipFile(VB2A_ZIP) as zf_vb2a:
        draw_panel_a(fig)
        pv = draw_panel_b_heatmap(fig, zf_fig)
        draw_panel_c_corr(fig, pv)
        draw_panel_d_dumbbell(fig, build_panel_d_df(zf_vb1, zf_fig))
        draw_panel_e_bars(fig, build_panel_e_df(zf_vb2a, zf_fig))

    stem = "Fig02_final"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
