"""Asymmetric, zero-repetition Nature-editorial Figure 4 for VirtualBiopsy (Fig04_final).

4 bespoke, staggered panels with zero repeated chart motifs:
- Panel A (Tall Left Tower): Adverse micro-shift anatomy (GSM6433586, 1,376 spots).
  Main dual-overlay E2F map shows BOTH VirtualBiopsy (VB-0.5R, blue dashed) and
  Active + Swap (crimson solid) simultaneously with center-to-center shift arrows
  (Core 1: 0.20 mm, Core 2: 0.52 mm, Core 3: 0.17 mm); tucked directly below are
  real official H&E histology (with Core-2 zoom box) and a high-magnification
  Core-2 shift inset (500 um scalebar on blended H&E + E2F).
- Panel B (Top-Right): 4-quadrant decoupling scatter (n = 189 finite pairs) with
  slim top & right KDE marginals and exact shares in all 4 quadrants.
- Panel C (Middle-Right): 1-dot-per-patient unit-dot diagram (NO bars!) displaying
  every single one of the 92 geometry-improved patient-operation pairs across
  all 6 cohorts (crimson backfire vs soft blue concordant).
- Panel D (Bottom Full-Width Panorama): "Geometric Plateau -> Molecular Cliff"
  landscape comparing 10 strategies across 6 cohorts (49-program joint loss vs
  VB-0.5R = 100%), IQR band, bold median trajectory, and ~81% molecular headroom.

Bold UPPERCASE labels (A-D). Inline (LUAD) tags. VirtualBiopsy / VB-0.5R
branding. Zero horizontal forest plots. Zero internal workflow/audit jargon.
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
from matplotlib.patches import Circle, ConnectionPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import gaussian_kde, spearmanr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
V2A_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_V2A_CONSTRUCTIVE_OPTIMIZATION_REVIEW.zip"
HE_DIR = Path(os.environ.get("VB_HE_DIR", "data/he_assets"))
FIG_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_H_MM = 208.0

# Locked Nature palette
COL_05R = "#0072B2"       # Deep ocean blue (VirtualBiopsy / VB-0.5R)
COL_DISC = "#C0392B"      # Crisp crimson (Active + Swap / backfire)
COL_DISC_BG = "#FBEAE8"   # Pale coral discordant quadrant tint
COL_INK = "#111111"
COL_MUTED = "#525C66"
COL_GRID = "#E6E9ED"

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
COHORT_STYLE = {
    "GSE307534": ("#0072B2", "o"),
    "GSE273378": ("#2B8CBE", "s"),
    "GSE316274": ("#56B4E9", "^"),
    "GSE210616": ("#E69F00", "v"),
    "GSE283052": ("#D55E00", "P"),
    "GSE278936": ("#009E73", "D"),
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.titlesize": 7.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 6.95,
    "axes.labelcolor": COL_INK,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": COL_INK,
    "ytick.color": COL_INK,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "legend.fontsize": 5.85,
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
                        px_len: float, label: str, pad_x: float = 0.055, pad_y: float = 0.062,
                        fontsize: float = 5.85):
    w = x1 - x0
    h = y0 - y1
    bx0 = x0 + pad_x * w
    bx1 = bx0 + px_len
    by = y0 - pad_y * h
    pill_px = 0.032 * w
    ax.add_patch(FancyBboxPatch(
        (bx0 - pill_px, by - 0.072 * h),
        (bx1 - bx0) + 2 * pill_px,
        0.114 * h,
        boxstyle="round,pad=0.0,rounding_size=" + str(0.015 * h),
        facecolor="white", edgecolor="none", alpha=0.90, zorder=15,
    ))
    ax.plot([bx0, bx1], [by, by], color=COL_INK, lw=1.6, solid_capstyle="butt", zorder=16)
    ax.text((bx0 + bx1) / 2.0, by - 0.018 * h, label,
            ha="center", va="bottom", fontsize=fontsize, fontweight="bold", color=COL_INK, zorder=16)


# ---------------------------------------------------------------------------
# PANEL A (Tall Left Tower): Dual-Overlay Shift Map + H&E + Core-2 Shift Zoom
# ---------------------------------------------------------------------------
def draw_panel_a_tower(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    he_img = Image.open(HE_DIR / "GSM6433586_hires.png").convert("RGB")
    he_arr = np.asarray(he_img, dtype=np.float32) / 255.0
    he_soft = np.clip(0.72 * he_arr + 0.28 * 1.0, 0.0, 1.0)
    sf = json.loads((HE_DIR / "GSM6433586_scalefactors.json").read_text(encoding="utf-8"))
    hires_s = float(sf["tissue_hires_scalef"])

    tp = pd.read_csv(
        HE_DIR / "GSM6433586_tissue_positions.csv",
        header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    )
    m4 = load_csv(zf_fig, "source_data/Fig04b_adverse_example_mask.csv")
    c4 = load_csv(zf_fig, "source_data/Fig04b_colour_and_score.csv")
    cen4 = load_csv(zf_fig, "source_data/Fig04b_adverse_example_centres.csv")
    loss4 = load_csv(zf_fig, "source_data/Fig04b_adverse_anchor_losses.csv")

    m4["array_col"] = np.rint(m4["x_mm"] / 0.05).astype(int)
    m4["array_row"] = np.rint(m4["y_mm"] / (0.05 * math.sqrt(3.0))).astype(int)
    mrg = m4.merge(tp, on=["array_row", "array_col"], how="inner")
    assert len(mrg) == len(m4) == 4992
    assert (mrg["in_tissue_x"] == mrg["in_tissue_y"]).all()

    px_x_all = mrg["pxl_col"].to_numpy(dtype=float) * hires_s
    px_y_all = mrg["pxl_row"].to_numpy(dtype=float) * hires_s
    X = np.c_[mrg["x_mm"].to_numpy(dtype=float), mrg["y_mm"].to_numpy(dtype=float), np.ones(len(mrg))]
    ax_coef, *_ = np.linalg.lstsq(X, px_x_all, rcond=None)
    ay_coef, *_ = np.linalg.lstsq(X, px_y_all, rcond=None)
    resid = np.hypot(X @ ax_coef - px_x_all, X @ ay_coef - px_y_all)
    assert resid.max() < 0.5
    px_per_mm = 0.5 * (math.hypot(ax_coef[0], ay_coef[0]) + math.hypot(ax_coef[1], ay_coef[1]))

    in_df = mrg[mrg["in_tissue_x"] == 1].merge(c4, left_on="ordinal", right_on="global_ordinal", how="inner")
    assert len(in_df) == 1376
    tx = in_df["pxl_col"].to_numpy(dtype=float) * hires_s
    ty = in_df["pxl_row"].to_numpy(dtype=float) * hires_s
    e2f = in_df["E2F_raw_spot"].to_numpy(dtype=float)
    vmin_e, vmax_e = float(np.nanpercentile(e2f, 1)), float(np.nanpercentile(e2f, 99))

    # Tight square bounding box around in-tissue spots
    pad_px = 68.0
    cx0, cx1 = max(0.0, float(tx.min()) - pad_px), min(float(he_arr.shape[1]), float(tx.max()) + pad_px)
    cy0, cy1 = max(0.0, float(ty.min()) - pad_px), min(float(he_arr.shape[0]), float(ty.max()) + pad_px)
    span = max(cx1 - cx0, cy1 - cy0)
    mid_x, mid_y = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    bx0, bx1 = mid_x - span / 2.0, mid_x + span / 2.0
    by0, by1 = mid_y + span / 2.0, mid_y - span / 2.0

    # Transform core centers (ordered 0,1,2 -> 1,2,3)
    c_orig = cen4[cen4["method"] == "original"].sort_values("core").reset_index(drop=True)
    c_swap = cen4[cen4["method"] == "active_swap"].sort_values("core").reset_index(drop=True)
    Xo = np.c_[c_orig["x_mm"], c_orig["y_mm"], np.ones(3)]
    Xs = np.c_[c_swap["x_mm"], c_swap["y_mm"], np.ones(3)]
    ox, oy = Xo @ ax_coef, Xo @ ay_coef
    sx, sy = Xs @ ax_coef, Xs @ ay_coef
    dists_mm = [math.hypot(c_swap.loc[i, "x_mm"] - c_orig.loc[i, "x_mm"],
                           c_swap.loc[i, "y_mm"] - c_orig.loc[i, "y_mm"]) for i in range(3)]
    core_r_px = 0.58 * px_per_mm

    # --- Top Main Dual-Overlay Tissue Map ---
    ax_m = fig.add_axes([0.044, 0.614, 0.340, 0.294])
    ax_m.set_facecolor("#F8FAFC")
    sc_m = ax_m.scatter(tx, ty, c=e2f, cmap="magma_r", vmin=vmin_e, vmax=vmax_e,
                        s=10.5, marker="o", linewidths=0, rasterized=True, zorder=2)

    for i in range(3):
        # VB-0.5R blue dashed ring
        ax_m.add_patch(Circle((ox[i], oy[i]), radius=core_r_px, fill=False,
                              edgecolor="white", lw=3.0, alpha=0.88, zorder=5))
        ax_m.add_patch(Circle((ox[i], oy[i]), radius=core_r_px, fill=False,
                              edgecolor=COL_05R, ls="--", lw=1.45, zorder=6))
        # Active + Swap crimson solid ring
        ax_m.add_patch(Circle((sx[i], sy[i]), radius=core_r_px, fill=False,
                              edgecolor="white", lw=2.8, alpha=0.85, zorder=7))
        ax_m.add_patch(Circle((sx[i], sy[i]), radius=core_r_px, fill=False,
                              edgecolor=COL_DISC, ls="-", lw=1.4, zorder=8))
        # Crisp white-outlined shift arrow connecting VB-0.5R -> Active + Swap
        ax_m.annotate("", xy=(sx[i], sy[i]), xytext=(ox[i], oy[i]),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30",
                                      color="white", lw=2.3, shrinkA=1, shrinkB=1), zorder=9)
        ax_m.annotate("", xy=(sx[i], sy[i]), xytext=(ox[i], oy[i]),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.28",
                                      color=COL_INK, lw=1.1, shrinkA=1, shrinkB=1), zorder=10)
        # Small core badge offset slightly from VB-0.5R ring
        ax_m.text(ox[i] - core_r_px * 1.18, oy[i] - core_r_px * 0.45,
                  f"C{i+1}", ha="center", va="center", fontsize=5.8, fontweight="bold",
                  color=COL_INK,
                  bbox=dict(facecolor="white", edgecolor="#CBD5E1", lw=0.45,
                            boxstyle="round,pad=0.14", alpha=0.92), zorder=11)

    ax_m.set_xlim(bx0, bx1)
    ax_m.set_ylim(by0, by1)
    ax_m.set_aspect("equal")
    ax_m.set_xticks([])
    ax_m.set_yticks([])
    for sp in ax_m.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.75)
    draw_pixel_scalebar(ax_m, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm")

    # Compact legend inside top-right white margin of ax_m
    ax_m.legend(handles=[
        Line2D([0], [0], color=COL_05R, ls="--", lw=1.4, label="VB-0.5R (MSE 0.080)"),
        Line2D([0], [0], color=COL_DISC, ls="-", lw=1.4, label="Active+Swap (MSE 0.204)"),
    ], loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=5.35,
        handlelength=1.4, handletextpad=0.35, frameon=True, facecolor="white",
        edgecolor="none", framealpha=0.88)

    # Vertical E2F colorbar right of A_main
    cax_a = fig.add_axes([0.395, 0.642, 0.011, 0.238])
    cb_a = fig.colorbar(sc_m, cax=cax_a)
    cb_a.ax.tick_params(labelsize=5.55, length=1.8, pad=1.5)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("Spot E2F score", fontsize=5.95, labelpad=2.5, color=COL_MUTED)

    l_orig = loss4[loss4["layout"] == 1940].iloc[0]
    l_swap = loss4[loss4["layout"] == 2454].iloc[0]
    fig.text(
        0.044, 0.916,
        f"MMD²: {l_orig['MMD2']:.4f} → {l_swap['MMD2']:.4f} (−6%)  ·  "
        f"MSE: {l_orig['joint_E2F_EMT_MSE']:.3f} → {l_swap['joint_E2F_EMT_MSE']:.3f} (+155%)",
        fontsize=6.05, ha="left", va="bottom", color=COL_DISC, fontweight="bold",
    )
    fig.text(0.044, 0.935, "Sub-millimeter shift backfire (GSM6433586)",
             fontsize=7.45, ha="left", va="bottom", color=COL_INK)

    # --- Core-2 Zoom Box coordinates (in hires pixels) ---
    zm_cx = 0.5 * (ox[1] + sx[1])
    zm_cy = 0.5 * (oy[1] + sy[1])
    zm_half = 0.98 * px_per_mm  # ~2.0 x 2.0 mm high-mag window
    zx0, zx1 = zm_cx - zm_half, zm_cx + zm_half
    zy0, zy1 = zm_cy + zm_half, zm_cy - zm_half  # y0 > y1

    # --- Bottom-Left: Official H&E Histology + Dashed Zoom Box ---
    ax_he = fig.add_axes([0.044, 0.432, 0.178, 0.154])
    ax_he.imshow(he_arr, origin="upper")
    ax_he.add_patch(Rectangle((zx0, zy1), zx1 - zx0, zy0 - zy1, fill=False,
                              edgecolor="white", lw=1.9, zorder=5))
    ax_he.add_patch(Rectangle((zx0, zy1), zx1 - zx0, zy0 - zy1, fill=False,
                              edgecolor=COL_INK, ls="--", lw=1.0, zorder=6))
    ax_he.set_xlim(bx0, bx1)
    ax_he.set_ylim(by0, by1)
    ax_he.set_aspect("equal")
    ax_he.set_xticks([])
    ax_he.set_yticks([])
    for sp in ax_he.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.75)
    draw_pixel_scalebar(ax_he, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm", fontsize=5.55)
    ax_he.set_title("H&E histology", fontsize=6.4, pad=3.2)

    # --- Bottom-Right: High-Magnification Core-2 Shift Zoom (blended H&E + E2F) ---
    ax_zm = fig.add_axes([0.244, 0.432, 0.178, 0.154])
    ax_zm.imshow(he_soft, origin="upper")
    # Overlay semi-transparent E2F spots inside zoom window
    sel_z = (tx >= zx0 - 60) & (tx <= zx1 + 60) & (ty >= zy1 - 60) & (ty <= zy0 + 60)
    ax_zm.scatter(tx[sel_z], ty[sel_z], c=e2f[sel_z], cmap="magma_r", vmin=vmin_e, vmax=vmax_e,
                  s=24, marker="o", alpha=0.60, linewidths=0, rasterized=True, zorder=3)
    # Rings + prominent shift arrow for Core 2
    ax_zm.add_patch(Circle((ox[1], oy[1]), radius=core_r_px, fill=False,
                           edgecolor="white", lw=3.0, alpha=0.92, zorder=5))
    ax_zm.add_patch(Circle((ox[1], oy[1]), radius=core_r_px, fill=False,
                           edgecolor=COL_05R, ls="--", lw=1.6, zorder=6))
    ax_zm.add_patch(Circle((sx[1], sy[1]), radius=core_r_px, fill=False,
                           edgecolor="white", lw=2.8, alpha=0.90, zorder=7))
    ax_zm.add_patch(Circle((sx[1], sy[1]), radius=core_r_px, fill=False,
                           edgecolor=COL_DISC, ls="-", lw=1.55, zorder=8))
    ax_zm.annotate("", xy=(sx[1], sy[1]), xytext=(ox[1], oy[1]),
                   arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.36",
                                   color="white", lw=3.0, shrinkA=1, shrinkB=1), zorder=9)
    ax_zm.annotate("", xy=(sx[1], sy[1]), xytext=(ox[1], oy[1]),
                   arrowprops=dict(arrowstyle="-|>,head_width=0.26,head_length=0.34",
                                   color=COL_INK, lw=1.35, shrinkA=1, shrinkB=1), zorder=10)
    # Distance pill
    ax_zm.text(0.5 * (ox[1] + sx[1]) + 0.14 * px_per_mm,
               0.5 * (oy[1] + sy[1]) + 0.03 * px_per_mm,
               f"{dists_mm[1]:.2f} mm", ha="left", va="center",
               fontsize=5.45, fontweight="bold", color=COL_INK,
               bbox=dict(facecolor="white", edgecolor="#CBD5E1", lw=0.4,
                         boxstyle="round,pad=0.14", alpha=0.92), zorder=11)

    ax_zm.set_xlim(zx0, zx1)
    ax_zm.set_ylim(zy0, zy1)
    ax_zm.set_aspect("equal")
    ax_zm.set_xticks([])
    ax_zm.set_yticks([])
    for sp in ax_zm.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(COL_INK)
        sp.set_linewidth(0.85)
    draw_pixel_scalebar(ax_zm, zx0, zx1, zy0, zy1, px_per_mm * 0.5, "500 µm", fontsize=5.35)
    ax_zm.set_title(f"C2 shift zoom (C1 {dists_mm[0]:.2f}, C3 {dists_mm[2]:.2f} mm)",
                    fontsize=5.95, pad=3.2)

    # Crisp dotted zoom connectors from H&E box to Zoom panel corners
    for (xy_a, xy_b) in [((zx1, zy1), (0, 1)), ((zx1, zy0), (0, 0))]:
        con = ConnectionPatch(xyA=xy_a, coordsA=ax_he.transData,
                              xyB=xy_b, coordsB=ax_zm.transAxes,
                              color="#64748B", lw=0.65, ls=":", zorder=20)
        fig.add_artist(con)

    # Subtle frame highlight behind tower label
    fig.text(0.014, 0.952, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# PANEL B (Top-Right): 4-Quadrant Decoupling Scatter + Dual KDE Marginals
# ---------------------------------------------------------------------------
def draw_panel_b_scatter(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    d4a = load_csv(zf_fig, "source_data/Fig04a_patient_design_geometry_and_RNA.csv")
    d4a = d4a.dropna(subset=["M3_geometry_improvement", "MSE_gain"]).copy()
    x = d4a["M3_geometry_improvement"].to_numpy(dtype=float)
    y = d4a["MSE_gain"].to_numpy(dtype=float)
    disc = d4a["discordant"].to_numpy(dtype=bool)
    op = d4a["operation"].to_numpy(dtype=int)
    n_tot = len(d4a)

    q1 = int(((x > 0) & (y > 0)).sum())
    q2 = int(((x <= 0) & (y > 0)).sum())
    q3 = int(((x <= 0) & (y <= 0)).sum())
    q4 = int(((x > 0) & (y <= 0)).sum())

    rho2 = spearmanr(d4a[d4a["operation"] == 2]["M3_geometry_improvement"],
                     d4a[d4a["operation"] == 2]["MSE_gain"]).statistic
    rho3 = spearmanr(d4a[d4a["operation"] == 3]["M3_geometry_improvement"],
                     d4a[d4a["operation"] == 3]["MSE_gain"]).statistic

    bx, by, bw, bh = 0.542, 0.644, 0.382, 0.218
    ax_b = fig.add_axes([bx, by, bw, bh])
    ax_top = fig.add_axes([bx, by + bh + 0.008, bw, 0.042])
    ax_rt = fig.add_axes([bx + bw + 0.008, by, 0.036, bh])

    xlim = (-0.036, 0.025)
    ylim = (-0.92, 0.60)
    ax_b.add_patch(Rectangle((0.0, ylim[0]), xlim[1], -ylim[0],
                             facecolor=COL_DISC_BG, edgecolor="none", zorder=0))
    ax_b.axvline(0.0, color="#64748B", ls="--", lw=0.75, zorder=1)
    ax_b.axhline(0.0, color="#64748B", ls="--", lw=0.75, zorder=1)

    for op_val, mk, sz in [(2, "o", 13), (3, "D", 14)]:
        sc_c = (op == op_val) & (~disc)
        sc_d = (op == op_val) & disc
        ax_b.scatter(x[sc_c], y[sc_c], s=sz, marker=mk, c=COL_05R, alpha=0.68,
                     edgecolor="white", lw=0.25, zorder=3)
        ax_b.scatter(x[sc_d], y[sc_d], s=sz + 2, marker=mk, c=COL_DISC, alpha=0.90,
                     edgecolor="white", lw=0.25, zorder=4)

    # Subtle 4-quadrant share callouts (stacked cleanly inside each quadrant)
    ax_b.text(-0.034, 0.54, f"Geom ↓ / RNA ↑  {q2/n_tot*100:.0f}%\nρ = {rho2:.2f} (2c), {rho3:.2f} (3c)",
              ha="left", va="top", fontsize=5.45, color=COL_MUTED, linespacing=1.22)
    ax_b.text(0.0235, 0.54, f"Win–win\n{q1/n_tot*100:.0f}% ({q1})",
              ha="right", va="top", fontsize=5.35, color="#005282", linespacing=1.15)
    ax_b.text(-0.034, -0.86, f"Both ↓  {q3/n_tot*100:.0f}% ({q3})",
              ha="left", va="bottom", fontsize=5.35, color=COL_MUTED)
    ax_b.text(0.0235, -0.86, f"Geom ↑ / RNA ↓\n{q4}/{q1+q4} ({q4/(q1+q4)*100:.1f}%)",
              ha="right", va="bottom", fontsize=5.95, color=COL_DISC,
              fontweight="bold", linespacing=1.18)

    ax_b.set_xlim(*xlim)
    ax_b.set_ylim(*ylim)
    ax_b.set_xticks([-0.03, -0.015, 0.0, 0.015])
    ax_b.set_xticklabels(["−0.03", "−0.015", "0", "+0.015"], fontsize=5.9)
    ax_b.set_yticks([-0.8, -0.4, 0.0, 0.4])
    ax_b.tick_params(axis="y", labelsize=5.95)
    ax_b.set_xlabel("Geometry MMD² gain (Active+Swap vs VB-0.5R)", fontsize=6.45, labelpad=2.0)
    ax_b.set_ylabel("E2F/EMT MSE gain", fontsize=6.45, labelpad=2.0)
    ax_b.legend(handles=[
        Line2D([0], [0], marker="o", ls="", ms=3.6, color=COL_05R, label="2c"),
        Line2D([0], [0], marker="D", ls="", ms=3.4, color=COL_05R, label="3c"),
        Line2D([0], [0], marker="o", ls="", ms=3.6, color=COL_DISC, label="Backfire"),
    ], loc="lower left", bbox_to_anchor=(0.01, 0.14), ncol=3,
        fontsize=5.35, handletextpad=0.2, columnspacing=0.65, frameon=False)

    # Top marginal KDE
    gx = np.linspace(xlim[0], xlim[1], 240)
    kde_x = gaussian_kde(x)(gx)
    ax_top.fill_between(gx, kde_x, where=(gx <= 0), color=COL_05R, alpha=0.22, lw=0)
    ax_top.fill_between(gx, kde_x, where=(gx >= 0), color=COL_DISC, alpha=0.28, lw=0)
    ax_top.plot(gx, kde_x, color="#334155", lw=0.8)
    ax_top.axvline(0.0, color="#64748B", ls="--", lw=0.65)
    ax_top.set_xlim(*xlim)
    ax_top.set_ylim(0.0, kde_x.max() * 1.18)
    ax_top.axis("off")
    ax_top.set_title(f"Geometry vs RNA gain (n = {n_tot} pairs)", fontsize=7.45, loc="left", pad=3.5)

    # Right marginal KDE
    gy = np.linspace(ylim[0], ylim[1], 240)
    kde_y = gaussian_kde(y)(gy)
    ax_rt.fill_betweenx(gy, kde_y, where=(gy >= 0), color=COL_05R, alpha=0.22, lw=0)
    ax_rt.fill_betweenx(gy, kde_y, where=(gy <= 0), color=COL_DISC, alpha=0.28, lw=0)
    ax_rt.plot(kde_y, gy, color="#334155", lw=0.8)
    ax_rt.axhline(0.0, color="#64748B", ls="--", lw=0.65)
    ax_rt.set_ylim(*ylim)
    ax_rt.set_xlim(0.0, kde_y.max() * 1.18)
    ax_rt.axis("off")

    fig.text(0.464, 0.952, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# PANEL C (Middle-Right): 1-Dot-Per-Patient Unit-Dot Diagram (92 pairs, NO bars!)
# ---------------------------------------------------------------------------
def draw_panel_c_unitdots(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    d4a = load_csv(zf_fig, "source_data/Fig04a_patient_design_geometry_and_RNA.csv")
    imp = d4a[d4a["M3_geometry_improvement"] > 0].copy()

    rows = []
    for acc in COHORT_ORDER:
        g = imp[imp["accession"] == acc]
        nd = int(g["discordant"].sum())
        nt = len(g)
        rows.append((acc, nd, nt, nd / nt * 100.0))
    rows.sort(key=lambda t: t[3], reverse=True)  # highest % at top

    ax_c = fig.add_axes([0.585, 0.432, 0.378, 0.130])
    ys = np.arange(len(rows))[::-1]

    for yi, (acc, nd, nt, pct) in zip(ys, rows):
        # Subtle faint row baseline
        ax_c.plot([-0.4, nt - 0.6], [yi, yi], color="#EEF2F6", lw=0.9, zorder=0)
        # Crimson backfire dots (left)
        if nd > 0:
            ax_c.scatter(np.arange(nd), np.full(nd, yi), s=22, color=COL_DISC,
                         edgecolor="white", lw=0.35, zorder=3)
        # Soft sky-blue concordant dots (right)
        if nt - nd > 0:
            ax_c.scatter(np.arange(nd, nt), np.full(nt - nd, yi), s=22,
                         facecolor="#BFDBFE", edgecolor=COL_05R, lw=0.55, zorder=3)
        # Crisp divider tick between backfire and concordant dots
        if 0 < nd < nt:
            ax_c.plot([nd - 0.5, nd - 0.5], [yi - 0.30, yi + 0.30], color="#475569", lw=0.75, zorder=4)
        # Right-end exact rate label
        ax_c.text(nt + 0.45, yi, f"{pct:.0f}% ({nd}/{nt})", ha="left", va="center",
                  fontsize=5.65, color=COL_INK)

    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([COHORT_SHORT[r[0]] for r in rows], fontsize=6.05)
    ax_c.set_xlim(-0.8, 42.5)
    ax_c.set_ylim(-0.62, 5.65)
    ax_c.set_xticks([])
    ax_c.tick_params(axis="y", length=0, pad=3.0)
    for sp in ["top", "right", "bottom"]:
        ax_c.spines[sp].set_visible(False)
    ax_c.spines["left"].set_color("#CBD5E1")
    ax_c.spines["left"].set_linewidth(0.6)

    ax_c.set_title("Geometry-improved pairs: 1 dot = 1 patient–design pair (n = 92)",
                   fontsize=7.15, loc="left", pad=13)
    ax_c.legend(handles=[
        Line2D([0], [0], marker="o", ls="", ms=4.2, color=COL_DISC, label="Backfire (RNA ↓)"),
        Line2D([0], [0], marker="o", ls="", ms=4.2, markerfacecolor="#BFDBFE",
               markeredgecolor=COL_05R, markeredgewidth=0.6, label="Concordant (RNA ↑)"),
    ], loc="lower left", bbox_to_anchor=(-0.02, 1.00), ncol=2,
        fontsize=5.55, handletextpad=0.25, columnspacing=1.0, frameon=False)
    fig.text(0.464, 0.588, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# PANEL D (Bottom Full-Width Panorama): Geometric Plateau -> Molecular Cliff
# ---------------------------------------------------------------------------
def draw_panel_d_landscape(fig: plt.Figure, zf_v2a: zipfile.ZipFile):
    v2h = load_csv(zf_v2a, "results/V2A_HALLMARK49_JOINT_LOSS.csv")
    s3 = v2h[
        (v2h["layer"] == "whole") &
        (v2h["operation"] == 3) &
        (v2h["support"] == "STRICT_MATCHED_PAIR") &
        (v2h["comparator"] == "OLD_RANDOM_POOL_M3_05R")
    ].copy()

    methods = [
        ("OLD_RANDOM_FEASIBLE", "Random"),
        ("OLD_SPATIALLY_BALANCED", "SBS"),
        ("OLD_MAXIMUM_COVERAGE", "Max-Cov"),
        ("OLD_RANDOM_POOL_M3_05R", "VirtualBiopsy\n(VB-0.5R)"),
        ("ACTIVE_SWAP_M3_05R", "Active\n+ Swap"),
        ("ACTIVE_SWAP_TOPO_COMPONENT", "Component"),
        ("ACTIVE_SWAP_DIFFUSION", "Diffusion"),
        ("EXPANDED_RANDOM_POOL_M3_05R", "4× pool"),
        ("ORACLE_JOINT49_ORIGINAL_POOL", "Oracle\n(base pool)"),
        ("ORACLE_JOINT49_SAME_UNION", "Oracle\n(union pool)"),
    ]
    m_keys = [m[0] for m in methods]
    m_lbls = [m[1] for m in methods]

    piv = s3[s3["accession"].isin(COHORT_ORDER) & s3["method"].isin(m_keys)].pivot(
        index="accession", columns="method", values="loss_ratio"
    )[m_keys].loc[COHORT_ORDER] * 100.0

    xs = np.arange(len(methods), dtype=float)
    ax_d = fig.add_axes([0.088, 0.088, 0.878, 0.252])

    # 3 subtle conceptual regime bands spanning the panorama
    ax_d.axvspan(-0.45, 2.5, facecolor="#F1F5F9", alpha=0.80, zorder=0)
    ax_d.axvspan(2.5, 7.5, facecolor="#FEF3C7", alpha=0.38, zorder=0)
    ax_d.axvspan(7.5, 9.65, facecolor="#DBEAFE", alpha=0.42, zorder=0)
    for xv in [2.5, 7.5]:
        ax_d.axvline(xv, color="#CBD5E1", ls=":", lw=0.85, zorder=1)

    ax_d.text(1.0, 168.0, "Baseline gains", ha="center", va="center",
              fontsize=6.15, fontweight="bold", color=COL_MUTED)
    ax_d.text(5.0, 168.0, "Geometric plateau (~96–100%)", ha="center", va="center",
              fontsize=6.15, fontweight="bold", color="#92400E")
    ax_d.text(8.55, 168.0, "Molecular cliff", ha="center", va="center",
              fontsize=6.15, fontweight="bold", color=COL_05R)

    # Horizontal 100% VB-0.5R baseline
    ax_d.axhline(100.0, color=COL_05R, ls="--", lw=0.8, alpha=0.55, zorder=1)

    # IQR band (p25 - p75) across 6 cohorts
    q25 = piv.quantile(0.25).to_numpy(dtype=float)
    med = piv.median().to_numpy(dtype=float)
    q75 = piv.quantile(0.75).to_numpy(dtype=float)
    ax_d.fill_between(xs, q25, q75, color="#475569", alpha=0.12, zorder=2)

    # Individual 6 cohort curves
    for acc in COHORT_ORDER:
        col, mk = COHORT_STYLE[acc]
        vals = piv.loc[acc].to_numpy(dtype=float)
        ax_d.plot(xs, vals, color=col, lw=0.95, alpha=0.68, marker=mk,
                  markersize=3.1, markeredgecolor="white", markeredgewidth=0.3,
                  label=COHORT_SHORT[acc], zorder=3)

    # Bold charcoal median trajectory
    ax_d.plot(xs, med, color=COL_INK, lw=2.35, zorder=5)
    ax_d.scatter(xs, med, s=42, marker="D", facecolor=COL_INK,
                 edgecolor="white", lw=0.8, zorder=6)
    # Highlight VirtualBiopsy anchor node at x = 3
    ax_d.scatter([3.0], [100.0], s=84, marker="D", facecolor=COL_05R,
                 edgecolor="white", lw=1.1, zorder=7)

    # Exact median value annotations positioned cleanly clear of IQR/lines
    y_offsets = [16, 15, 16, -15, 20, -16, -16, -16, -18, -12]
    for xi, mv, dy in zip(xs, med, y_offsets):
        if xi == 9:
            ax_d.text(xi, mv - 9.0, f"{mv:.0f}%", ha="center", va="top",
                      fontsize=6.35, fontweight="bold", color=COL_05R, zorder=8)
        else:
            va = "bottom" if dy > 0 else "top"
            ax_d.text(xi, mv + dy, f"{mv:.0f}%", ha="center", va=va,
                      fontsize=6.05, fontweight="bold",
                      color=COL_05R if xi in (3, 8) else COL_INK,
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.45, alpha=0.80), zorder=8)

    # Right-edge vertical double-headed headroom bracket (19.3% <-> 100%)
    ax_d.annotate("", xy=(9.34, 19.3), xytext=(9.34, 100.0),
                  arrowprops=dict(arrowstyle="<->", color=COL_05R, lw=1.35), zorder=7)
    ax_d.text(9.39, 60.0, "~81%\nheadroom", ha="left", va="center",
              fontsize=5.85, fontweight="bold", color=COL_05R, linespacing=1.15)

    ax_d.set_xticks(xs)
    ax_d.set_xticklabels(m_lbls, fontsize=6.05, linespacing=1.12)
    xt = ax_d.get_xticklabels()
    xt[3].set_color(COL_05R)
    xt[3].set_fontweight("bold")
    ax_d.set_xlim(-0.45, 9.85)
    ax_d.set_ylim(0.0, 178.0)
    ax_d.set_yticks([0, 25, 50, 75, 100, 125, 150])
    ax_d.set_yticklabels(["0%", "25%", "50%", "75%", "100%", "125%", "150%"], fontsize=6.1)
    ax_d.yaxis.grid(True, color=COL_GRID, lw=0.5, zorder=0)
    ax_d.set_ylabel("49-program joint MSE\n(% of VB-0.5R)", fontsize=6.7, labelpad=2.5)
    ax_d.set_title("From geometric plateau to expression-aware headroom (3 cores, 6 cohorts)",
                   fontsize=7.6, loc="left", pad=15)
    ax_d.legend(loc="lower right", bbox_to_anchor=(1.00, 1.00), ncol=6,
                fontsize=5.45, handlelength=1.25, handletextpad=0.3, columnspacing=0.9, frameon=False)
    fig.text(0.014, 0.376, "D", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FIG_ZIP) as zf_fig, zipfile.ZipFile(V2A_ZIP) as zf_v2a:
        draw_panel_a_tower(fig, zf_fig)
        draw_panel_b_scatter(fig, zf_fig)
        draw_panel_c_unitdots(fig, zf_fig)
        draw_panel_d_landscape(fig, zf_v2a)

    stem = "Fig04_final"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
