"""Nature Biotechnology / Nature Cell Biology-grade Figure 6 for VirtualBiopsy (Fig06_final).

Template 1 — harmonized 100% with the Okabe-Ito palette locked in Figures 1-5:
- Panel A (Top Left, S2-omics Nat. Cell Biol. 2025 Fig. 6a/c style): Tightly
  cropped horizontal 3-slide H&E strip with thin neutral grey borders (zero thick
  colored boxes, zero internal text bars covering tissue), showing real VB-0.5R
  3-core plans across morphology regimes (1, 2, 3).
- Panel B (Top Right): Search-rescue-to-physical-wall dumbbell (1-, 2-, 3-core;
  base vs 4-fold vs physical tissue ceiling across 7,552 layouts/core).
- Panel C (Middle Left): 2D Operating-Envelope Phase Diagram across all 59 unseen
  external sections (Area mm^2 vs Edge-spot fraction %, thin-plate RBF contours)
  with pinned landmarks (1, 2, 3) harmonized with Panel A.
- Panel D (Middle Right): Relative tail-risk RMSE reduction vs Random (%) across
  Mean, P90, P95, Worst 10% for deployable methods (SBS, Max-Cov, VB-0.5R) in
  exact Figures 3 & 5 colors, cleanly removing Oracle49 so method separation pops.
- Panel E (Bottom Full-Width, Saelens Nat. Biotechnol. 2019 Fig. 5 style):
  Crisp white question boxes connected by smooth cubic Bezier curves into
  two-tone pointer ribbon cards with mini schematic bays, paired with a tiled
  6-column rating heatmap using Okabe-Ito pastel tints derived directly from
  Figures 1-5.

Bold UPPERCASE panel letters (A-E). VirtualBiopsy / VB-0.5R branding. Zero
internal workflow/audit/AI jargon.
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
from matplotlib.patches import (
    Circle,
    Ellipse,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RBFInterpolator

# ---------------------------------------------------------------------------
# Paths & dimensions
# ---------------------------------------------------------------------------
FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
FEXT_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_EXTERNAL_VALIDATION_REVIEW.zip"
HE_DIR = Path(os.environ.get("VB_HE_DIR", "data/he_assets"))
FIG_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_H_MM = 208.0

# ---------------------------------------------------------------------------
# Locked Okabe-Ito Palette (exact match to Figures 1-5)
# ---------------------------------------------------------------------------
COL_05R = "#0072B2"       # Deep ocean blue (VirtualBiopsy / VB-0.5R)
COL_MAXCOV = "#009E73"    # Sage emerald (Max-Coverage / compact intact)
COL_SBS = "#E69F00"       # Amber gold (SBS / high-edge irregular)
COL_LOSS = "#D55E00"      # Terracotta (fragmented / caution)
COL_RAND = "#7C8794"      # Slate gray (Random / out of scope)
COL_INK = "#111111"
COL_MUTED = "#525C66"
COL_GRID = "#E6E9ED"

# Rating heatmap pastel tints harmonized directly with Figures 1-5 Okabe-Ito hues
BG_BLUE, FG_BLUE = "#C6E2F2", "#0B3954"
BG_GREEN, FG_GREEN = "#C7ECE0", "#065F46"
BG_AMBER, FG_AMBER = "#FDE8BC", "#7C4A03"
BG_CORAL, FG_CORAL = "#F6D1C4", "#7C2D12"
BG_NEUT, FG_NEUT = "#F1F5F9", "#64748B"

# Visium hexagonal spot area: pitch = 0.1 mm -> sqrt(3)/2 * 0.1^2 mm^2
SPOT_AREA_MM2 = 0.5 * math.sqrt(3.0) * 0.1 * 0.1

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.6,
    "axes.titlesize": 7.05,
    "axes.titleweight": "normal",
    "axes.labelsize": 6.25,
    "axes.labelcolor": COL_INK,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": COL_INK,
    "ytick.color": COL_INK,
    "xtick.labelsize": 5.7,
    "ytick.labelsize": 5.7,
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "legend.fontsize": 5.2,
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


def draw_scalebar_topright(ax: plt.Axes, bx0: float, bx1: float, by0: float, by1: float,
                           px_len: float, label: str = "1 mm"):
    w = bx1 - bx0
    h = by0 - by1
    sb1 = bx1 - 0.052 * w
    sb0 = sb1 - px_len
    sby = by1 + 0.098 * h
    pad_x = 0.028 * w
    ax.add_patch(FancyBboxPatch(
        (sb0 - pad_x, sby - 0.068 * h),
        (sb1 - sb0) + 2.0 * pad_x,
        0.105 * h,
        boxstyle="round,pad=0.0,rounding_size=" + str(0.015 * h),
        facecolor="white", edgecolor="none", alpha=0.88, zorder=14,
    ))
    ax.plot([sb0, sb1], [sby, sby], color=COL_INK, lw=1.35, solid_capstyle="butt", zorder=15)
    ax.text(0.5 * (sb0 + sb1), sby - 0.012 * h, label,
            ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=COL_INK, zorder=15)


# ---------------------------------------------------------------------------
# Panel A — S2-omics Style Clean Tight Horizontal 3-Slide H&E Strip
# ---------------------------------------------------------------------------
def draw_panel_a_strip(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    dec = load_csv(zf_fig, "source_data/Fig06a_software_footprint_decision.csv").set_index("GSM")

    specs = [
        (1, "GSM8283904", "1", "Compact intact (HNSCC)", COL_MAXCOV),
        (2, "GSM8283918", "2", "High-edge (HNSCC)", COL_SBS),
        (3, "GSM8349891", "3", "Fragmented (Gastric)", COL_LOSS),
    ]
    w_sub = 0.186
    h_sub = w_sub * (FIG_W_MM / FIG_H_MM)  # exact square = 0.16096
    xs = [0.022, 0.219, 0.416]             # clean hairline gap = 0.011 (~2.0 mm)
    y0_ax = 0.772

    for idx, gsm, badge_n, morph_lbl, badge_col in specs:
        k = idx - 1
        img = np.asarray(Image.open(HE_DIR / f"{gsm}_hires.png").convert("RGB"), dtype=np.float32) / 255.0
        img_soft = np.clip(0.80 * img + 0.20 * 1.0, 0.0, 1.0)
        sf = json.loads((HE_DIR / f"{gsm}_scalefactors.json").read_text(encoding="utf-8"))
        hires_s = float(sf["tissue_hires_scalef"])

        tp = pd.read_csv(
            HE_DIR / f"{gsm}_tissue_positions.csv",
            header=None, names=["bc", "in_t", "ar", "ac", "pr", "pc"],
        )
        mask = load_csv(zf_fig, f"source_data/Fig06a_{idx}_software_output_mask.csv")
        cent = load_csv(zf_fig, f"source_data/Fig06a_{idx}_software_output_centres.csv").sort_values("core")
        fp = load_csv(zf_fig, f"source_data/Fig06a_{idx}_software_output_footprint_0p5R.csv")

        mask["ac"] = np.rint(mask["x_mm"] / 0.05).astype(int)
        mask["ar"] = np.rint(mask["y_mm"] / (0.05 * math.sqrt(3.0))).astype(int)
        mrg = mask.merge(tp, on=["ar", "ac"], how="inner")
        assert len(mrg) == 4992 and (mrg["in_tissue"] == mrg["in_t"]).all()

        px_x = mrg["pc"].to_numpy(dtype=float) * hires_s
        px_y = mrg["pr"].to_numpy(dtype=float) * hires_s
        X = np.c_[mrg["x_mm"].to_numpy(dtype=float), mrg["y_mm"].to_numpy(dtype=float), np.ones(len(mrg))]
        cx_c, *_ = np.linalg.lstsq(X, px_x, rcond=None)
        cy_c, *_ = np.linalg.lstsq(X, px_y, rcond=None)
        resid = np.hypot(X @ cx_c - px_x, X @ cy_c - px_y)
        assert resid.max() < 0.5
        px_per_mm = 0.5 * (math.hypot(cx_c[0], cy_c[0]) + math.hypot(cx_c[1], cy_c[1]))
        ord_to_xy = dict(zip(mrg["ordinal"].to_numpy(dtype=int), zip(px_x, px_y)))

        Xc = np.c_[cent["x_mm"].to_numpy(dtype=float), cent["y_mm"].to_numpy(dtype=float), np.ones(len(cent))]
        ccx, ccy = Xc @ cx_c, Xc @ cy_c
        core_r_px = 0.58 * px_per_mm

        # Symmetric tight crop around tissue + 3-core rings (pad = 14 px, no internal text bar)
        in_t = mrg["in_tissue"].to_numpy() == 1
        all_x = np.concatenate([px_x[in_t], ccx - core_r_px, ccx + core_r_px])
        all_y = np.concatenate([px_y[in_t], ccy - core_r_px, ccy + core_r_px])
        pad_px = 14.0
        lx0 = max(0.0, float(all_x.min()) - pad_px)
        lx1 = min(float(img.shape[1]), float(all_x.max()) + pad_px)
        ly0 = max(0.0, float(all_y.min()) - pad_px)
        ly1 = min(float(img.shape[0]), float(all_y.max()) + pad_px)
        span = max(lx1 - lx0, ly1 - ly0)
        mx, my = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)
        bx0, bx1 = mx - span / 2.0, mx + span / 2.0
        by0, by1 = my + span / 2.0, my - span / 2.0

        ax = fig.add_axes([xs[k], y0_ax, w_sub, h_sub])
        ax.imshow(img_soft, origin="upper")

        # Selected VB-0.5R footprint spots
        pts = np.array([ord_to_xy[int(o)] for o in fp["global_ordinal"].to_numpy()])
        ax.scatter(pts[:, 0], pts[:, 1], s=2.0, color=COL_05R, alpha=0.48,
                   linewidths=0, marker="o", rasterized=True, zorder=3)

        # Planned 3-core centers + dashed triangle + white-haloed blue rings
        ax.add_patch(Polygon(np.c_[ccx, ccy], closed=True, fill=False,
                             edgecolor="white", lw=1.65, alpha=0.88, zorder=4))
        ax.add_patch(Polygon(np.c_[ccx, ccy], closed=True, fill=False,
                             edgecolor=COL_05R, ls="--", lw=0.95, zorder=5))
        for px, py in zip(ccx, ccy):
            ax.add_patch(Circle((px, py), radius=core_r_px, fill=False,
                                edgecolor="white", lw=2.0, alpha=0.92, zorder=6))
            ax.add_patch(Circle((px, py), radius=core_r_px, fill=False,
                                edgecolor=COL_05R, lw=1.18, zorder=7))

        # Top-left circular landmark badge (1, 2, 3) harmonized with Panel C
        ax.scatter([bx0 + 0.095 * (bx1 - bx0)], [by1 + 0.095 * (by0 - by1)],
                   s=92, color=badge_col, edgecolor="white", lw=0.95, zorder=12)
        ax.text(bx0 + 0.095 * (bx1 - bx0), by1 + 0.095 * (by0 - by1), badge_n,
                ha="center", va="center", fontsize=5.65, fontweight="bold", color="white", zorder=13)

        # Top-right compact 1 mm scalebar
        draw_scalebar_topright(ax, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm")

        ax.set_xlim(bx0, bx1)
        ax.set_ylim(by0, by1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        # S2-omics style crisp thin neutral grey border (no heavy colored border)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.6)

        r = dec.loc[gsm]
        yld = float(r["n_strict"]) / float(r["n_all"]) * 100.0
        area_mm2 = int(in_t.sum()) * SPOT_AREA_MM2
        edge_pct = float(r["edge"]) * 100.0
        yld_str = f"{yld:.0f}%" if yld >= 10 else f"{yld:.1f}%"

        ax.set_title(morph_lbl, fontsize=5.45, pad=2.8, color=COL_INK)
        fig.text(
            xs[k] + w_sub / 2.0, y0_ax - 0.008,
            f"Yield {yld_str} · {area_mm2:.1f} mm² · Edge {edge_pct:.0f}%",
            ha="center", va="top", fontsize=5.0, color=COL_MUTED,
        )

    fig.text(0.022, 0.954, "VB-0.5R 3-core morphology regimes",
             fontsize=7.2, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.970, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# Panel B — Top-Right Search Rescue vs Physical Wall Dumbbell
# ---------------------------------------------------------------------------
def draw_panel_b_dumbbell(fig: plt.Figure, zf_ext: zipfile.ZipFile):
    e1 = load_csv(zf_ext, "results/GSE268014_COHORT_GEOMETRY_EFFICIENCY.csv")
    e2 = load_csv(zf_ext, "results/GSE270678_COHORT_GEOMETRY_EFFICIENCY.csv")
    ef = pd.concat([e1, e2], ignore_index=True)
    tot = ef.groupby(["design", "pool"])[
        ["planned_anchors", "n_strict", "n_common_fallback", "n_physically_unavailable"]
    ].sum().reset_index()
    tot["yield_pct"] = tot["n_strict"] / tot["planned_anchors"] * 100.0
    tot["phys_max_pct"] = (tot["planned_anchors"] - tot["n_physically_unavailable"]) / tot["planned_anchors"] * 100.0

    ax_b = fig.add_axes([0.674, 0.772, 0.306, 0.161])
    rows = [(1, 2.0, "1-core"), (2, 1.0, "2-core"), (3, 0.0, "3-core")]

    for des, yi, lbl in rows:
        sub = tot[tot["design"] == des]
        b_val = float(sub[sub["pool"] == "1x"]["yield_pct"].iloc[0])
        f_val = float(sub[sub["pool"] == "4x"]["yield_pct"].iloc[0])
        p_max = float(sub[sub["pool"] == "1x"]["phys_max_pct"].iloc[0])
        gain = f_val - b_val

        ax_b.add_patch(Rectangle(
            (p_max, yi - 0.30), 100.0 - p_max, 0.60,
            facecolor="#EEF2F6", edgecolor="#CBD5E1", lw=0.35, hatch="///", zorder=1,
        ))
        ax_b.plot([p_max, p_max], [yi - 0.34, yi + 0.34], color=COL_INK, lw=1.45,
                  solid_capstyle="butt", zorder=4)
        ax_b.plot([b_val, f_val], [yi, yi], color=COL_05R, lw=2.0, zorder=3)
        ax_b.scatter([b_val], [yi], s=28, facecolor="white", edgecolor=COL_05R, lw=1.1, zorder=5)
        ax_b.scatter([f_val], [yi], s=32, facecolor=COL_05R, edgecolor="white", lw=0.55, zorder=6)

        if des == 1:
            ax_b.text(0.5 * (b_val + f_val), yi + 0.25, f"+{gain:.0f} pp",
                      ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=COL_05R, zorder=7)
            ax_b.text(p_max + 2.0, yi, f"Limit {p_max:.0f}%",
                      ha="left", va="center", fontsize=5.0, color="#334155",
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.45, alpha=0.88), zorder=7)
        else:
            ax_b.text(p_max + 2.2, yi, f"+{gain:.1f} pp · limit {p_max:.0f}%",
                      ha="left", va="center", fontsize=5.0, color="#334155",
                      bbox=dict(facecolor="white", edgecolor="none", pad=0.45, alpha=0.88), zorder=7)

    ax_b.set_yticks([2.0, 1.0, 0.0])
    ax_b.set_yticklabels(["1-core", "2-core", "3-core"], fontsize=5.6)
    ax_b.set_xlim(0.0, 100.0)
    ax_b.set_ylim(-0.55, 2.65)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=5.4)
    ax_b.set_xlabel("Comparable yield (%)", fontsize=5.85, labelpad=1.8)
    ax_b.legend(handles=[
        Line2D([0], [0], marker="o", ls="", ms=3.8, markerfacecolor="white",
               markeredgecolor=COL_05R, markeredgewidth=0.95, label="Base"),
        Line2D([0], [0], marker="o", ls="", ms=3.9, markerfacecolor=COL_05R,
               markeredgecolor="white", markeredgewidth=0.4, label="4-fold"),
        Line2D([0], [0], marker="|", ls="", ms=5.5, markeredgecolor=COL_INK,
               markeredgewidth=1.25, label="Elig. limit"),
    ], loc="lower left", bbox_to_anchor=(-0.02, 1.00), ncol=3,
        fontsize=5.0, handletextpad=0.20, columnspacing=0.65, frameon=False)

    fig.text(0.674, 0.954, "Search rescue vs anchor eligibility limit",
             fontsize=6.9, ha="left", va="bottom", color=COL_INK)
    fig.text(0.626, 0.970, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# Panel C — 2D Operating-Envelope Phase Diagram (Row 2 Left, n = 59)
# ---------------------------------------------------------------------------
def draw_panel_c_phase(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    cen = load_csv(zf_fig, "source_data/Fig06a_morphology_selection_census.csv").copy()
    cen["area_mm2"] = cen["area"] * SPOT_AREA_MM2
    cen["edge_pct"] = cen["edge"] * 100.0
    cen["yield_pct"] = cen["strict"] / 128.0 * 100.0
    cen["study"] = np.where(cen["sid"].str.startswith("GSM8283"), "HNSCC", "Gastric")

    ax_c = fig.add_axes([0.068, 0.422, 0.436, 0.258])
    xlim = (2.5, 45.5)
    ylim = (12.0, 84.5)

    pts_norm = np.c_[cen["area_mm2"].to_numpy() / 45.0, cen["edge_pct"].to_numpy() / 80.0]
    rbf = RBFInterpolator(pts_norm, cen["yield_pct"].to_numpy(), kernel="thin_plate_spline", smoothing=0.35)
    gx = np.linspace(xlim[0], xlim[1], 140)
    gy = np.linspace(ylim[0], ylim[1], 140)
    GX, GY = np.meshgrid(gx, gy)
    Z = np.clip(rbf(np.c_[GX.ravel() / 45.0, GY.ravel() / 80.0]).reshape(GX.shape), 0.0, 62.0)

    cmap_p = mpl.colormaps["YlGnBu"]
    ax_c.contourf(GX, GY, Z, levels=np.linspace(0, 60, 13), cmap=cmap_p, alpha=0.28, zorder=0)
    cs = ax_c.contour(GX, GY, Z, levels=[10, 25, 40], colors=["#64748B", "#0F4C81", "#08306B"],
                      linestyles=["--", "-", "-"], linewidths=[0.8, 0.9, 0.9], alpha=0.72, zorder=1)
    ax_c.clabel(cs, fmt=lambda v: f"{v:.0f}%", fontsize=5.0, inline=True, inline_spacing=2.5)

    ax_c.plot([15.0, 15.0], [ylim[0], 40.0], color=COL_MAXCOV, ls=":", lw=1.05, zorder=2)
    ax_c.plot([15.0, xlim[1]], [40.0, 40.0], color=COL_MAXCOV, ls=":", lw=1.05, zorder=2)
    ax_c.text(15.8, 13.6, "Empirical high-yield region\n(Area ≥ 15 mm², Edge < 40%)",
              ha="left", va="bottom", fontsize=5.0, fontweight="bold",
              color=FG_GREEN, linespacing=1.18,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85), zorder=3)
    ax_c.text(3.6, 83.0, "Marginal / infeasible\n(use 2 cores or strip)",
              ha="left", va="top", fontsize=5.0, fontweight="bold",
              color=FG_CORAL, linespacing=1.18,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85), zorder=3)

    sc_last = None
    for st, mk in [("HNSCC", "o"), ("Gastric", "^")]:
        sub = cen[cen["study"] == st]
        sc_last = ax_c.scatter(
            sub["area_mm2"], sub["edge_pct"], c=sub["yield_pct"],
            cmap=cmap_p, vmin=0.0, vmax=60.0, s=26 if st == "HNSCC" else 30,
            marker=mk, edgecolor=COL_INK, lw=0.42, zorder=4,
        )

    pins = [
        ("GSM8283904", "1", COL_MAXCOV, (-5.4, 7.2)),
        ("GSM8283918", "2", COL_SBS, (5.4, -4.4)),
        ("GSM8349891", "3", COL_LOSS, (6.0, -2.5)),
    ]
    for gsm, bnum, bcol, (dx, dy) in pins:
        r = cen[cen["sid"] == gsm].iloc[0]
        px, py = float(r["area_mm2"]), float(r["edge_pct"])
        ax_c.scatter([px], [py], s=70, facecolor="none", edgecolor=bcol, lw=1.45, zorder=6)
        ax_c.annotate("", xy=(px, py), xytext=(px + dx, py + dy),
                      arrowprops=dict(arrowstyle="-", color=bcol, lw=0.8, shrinkA=4.5, shrinkB=4.5), zorder=6)
        ax_c.scatter([px + dx], [py + dy], s=84, color=bcol, edgecolor="white", lw=0.85, zorder=7)
        ax_c.text(px + dx, py + dy, bnum, ha="center", va="center",
                  fontsize=5.25, fontweight="bold", color="white", zorder=8)

    ax_c.set_xlim(*xlim)
    ax_c.set_ylim(*ylim)
    ax_c.set_xticks([5, 15, 25, 35, 45])
    ax_c.set_yticks([20, 40, 60, 80])
    ax_c.set_yticklabels(["20%", "40%", "60%", "80%"])
    ax_c.set_xlabel("Tissue capture area (mm²)", fontsize=6.15, labelpad=2.2)
    ax_c.set_ylabel("Edge-spot fraction (%)", fontsize=6.15, labelpad=1.8)
    ax_c.set_title("3-core operating envelope (n = 59)", fontsize=7.05, loc="left", pad=12)

    cax_c = fig.add_axes([0.384, 0.696, 0.120, 0.009])
    cb_c = fig.colorbar(sc_last, cax=cax_c, orientation="horizontal")
    cb_c.set_ticks([0, 30, 60])
    cb_c.set_ticklabels(["0%", "30%", "60%"])
    cb_c.ax.tick_params(labelsize=4.9, length=1.4, pad=0.8)
    cb_c.outline.set_linewidth(0.45)
    cax_c.xaxis.set_ticks_position("top")
    cax_c.set_title("3-core yield", fontsize=5.0, pad=6.5, color=COL_MUTED)

    ax_c.legend(handles=[
        Line2D([0], [0], marker="o", ls="", ms=4.0, markerfacecolor="#64748B",
               markeredgecolor=COL_INK, markeredgewidth=0.42, label="HNSCC (26)"),
        Line2D([0], [0], marker="^", ls="", ms=4.2, markerfacecolor="#64748B",
               markeredgecolor=COL_INK, markeredgewidth=0.42, label="Gastric (33)"),
    ], loc="upper right", bbox_to_anchor=(0.985, 0.98), fontsize=5.05,
        handletextpad=0.22, frameon=True, facecolor="white", edgecolor="none", framealpha=0.88)

    fig.text(0.010, 0.714, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# Panel D — Relative Tail-Risk RMSE Reduction vs Random (%) (Figs 3 & 5 colors)
# ---------------------------------------------------------------------------
def draw_panel_d_relative_tails(fig: plt.Figure, zf_ext: zipfile.ZipFile):
    df = load_csv(zf_ext, "results/FEXT_JOINT49_TAILS_AND_MAE.csv")
    sub = df[
        (df["scope"] == "STRICT") &
        (df["pool"] == "1x") &
        (df["design"] == "same_section_2plus3")
    ].copy()

    # Exact deployable methods & exact Figures 3 & 5 Okabe-Ito colors (Oracle49 removed so gap pops!)
    methods = [
        ("Spatially balanced sampling", "SBS", COL_SBS, "-", 1.25, "s", 2.8, 3),
        ("Maximum-coverage", "Max-Cov", COL_MAXCOV, "-", 1.38, "^", 3.1, 4),
        ("M3 geometric 0.5R", "VB-0.5R", COL_05R, "-", 2.15, "o", 3.8, 6),
    ]
    xs = np.array([0, 1, 2, 3])
    q_labels = ["Mean", "P90", "P95", "Worst 10%"]

    panels = [
        ("GSE268014", "HNSCC (n = 25)", 0.558, {"M3 geometric 0.5R": -1.2, "Maximum-coverage": -0.7, "Spatially balanced sampling": 0.9}),
        ("GSE270678", "Gastric (n = 19)", 0.422, {"M3 geometric 0.5R": -1.2, "Spatially balanced sampling": -0.3, "Maximum-coverage": 1.6}),
    ]

    for k, (st, st_lbl, y0, dy_map) in enumerate(panels):
        ax = fig.add_axes([0.592, y0, 0.388, 0.122])
        d_st = sub[sub["study"] == st].set_index("method")
        ax.grid(axis="y", color=COL_GRID, lw=0.45, zorder=0)
        ax.axhline(0.0, color=COL_RAND, ls="--", lw=0.9, zorder=1)

        def _raw_q(mname: str) -> np.ndarray:
            r = d_st.loc[mname]
            return np.array([
                math.sqrt(float(r["patient_mean_joint_MSE"])),
                float(r["p90_joint_RMSE"]),
                float(r["p95_joint_RMSE"]),
                float(r["worst10_joint_RMSE_mean"]),
            ])

        v_rand = _raw_q("Random-feasible")
        rel_mc = (_raw_q("Maximum-coverage") / v_rand - 1.0) * 100.0
        rel_vb = (_raw_q("M3 geometric 0.5R") / v_rand - 1.0) * 100.0

        # Soft ocean-blue band highlighting VB-0.5R advantage over Max-Cov
        ax.fill_between(xs, rel_vb, rel_mc, where=(rel_mc >= rel_vb),
                        color=COL_05R, alpha=0.17, zorder=1)

        for mname, mlbl, mcol, mls, mlw, mmk, mms, mz in methods:
            rel_v = (_raw_q(mname) / v_rand - 1.0) * 100.0
            ax.plot(xs, rel_v, color=mcol, ls=mls, lw=mlw, marker=mmk, markersize=mms,
                    markerfacecolor=mcol, markeredgecolor="white", markeredgewidth=0.42, zorder=mz)
            # Direct non-overlapping endpoint label at Worst 10%
            end_y = float(rel_v[-1]) + dy_map[mname]
            ax.text(3.09, end_y, f"{rel_v[-1]:+.1f}%", ha="left", va="center",
                    fontsize=5.0, fontweight="bold" if mname == "M3 geometric 0.5R" else "normal",
                    color="#0B3954" if mname == "M3 geometric 0.5R" else (FG_GREEN if mname == "Maximum-coverage" else FG_AMBER),
                    zorder=8)

        ax.text(0.025, 0.10, st_lbl, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=5.25, fontweight="bold", color=COL_INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.82), zorder=8)

        ax.set_xlim(-0.14, 3.68)
        ax.set_ylim(-20.8, 2.2)
        ax.set_yticks([0, -5, -10, -15, -20])
        ax.set_yticklabels(["0%", "−5%", "−10%", "−15%", "−20%"], fontsize=5.35)
        ax.set_xticks(xs)
        if k == 0:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=0)
        else:
            ax.set_xticklabels(q_labels, fontsize=5.65)
            ax.set_xlabel("Patient error quantile", fontsize=6.05, labelpad=2.0)

    fig.text(0.592, 0.706, "Tail-risk protection vs Random (unseen cohorts)",
             fontsize=7.05, ha="left", va="bottom", color=COL_INK)
    d_leg = fig.add_axes([0.584, 0.682, 0.402, 0.022])
    d_leg.axis("off")
    d_leg.legend(
        handles=[
            Line2D([0], [0], color=COL_RAND, ls="--", lw=0.9, label="Random (0%)"),
            Line2D([0], [0], color=COL_SBS, ls="-", lw=1.25, marker="s", ms=2.8,
                   markeredgecolor="white", markeredgewidth=0.35, label="SBS"),
            Line2D([0], [0], color=COL_MAXCOV, ls="-", lw=1.38, marker="^", ms=3.1,
                   markeredgecolor="white", markeredgewidth=0.35, label="Max-Cov"),
            Line2D([0], [0], color=COL_05R, ls="-", lw=2.15, marker="o", ms=3.8,
                   markeredgecolor="white", markeredgewidth=0.35, label="VB-0.5R"),
        ],
        loc="center left", ncol=4, fontsize=5.0, handlelength=1.05, handletextpad=0.32,
        columnspacing=1.45, frameon=False,
    )
    fig.text(0.543, 0.551, "RMSE change vs Random (%)", rotation=90,
             ha="center", va="center", fontsize=6.0, color=COL_INK)
    fig.text(0.530, 0.714, "D", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# Panel E — Saelens (Nat. Biotechnol. 2019 Fig. 5) Smooth Bezier Decision Tree
#           + Two-Tone Pointer Ribbon Cards + Figs 1-5 Harmonized Heatmap
# ---------------------------------------------------------------------------
def _bezier_arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float,
                  color: str = "#64748B", lw: float = 1.75, ls: str = "-",
                  bend: float = 0.48, alpha: float = 0.55):
    """Soft translucent cubic Bezier flow ribbon (Nature-style, zero stiff wires)."""
    dx = x1 - x0
    verts = [
        (x0, y0),
        (x0 + bend * dx, y0),
        (x1 - bend * dx, y1),
        (x1 - 0.009, y1),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    ax.add_patch(PathPatch(MplPath(verts, codes), fill=False, edgecolor=color,
                           lw=lw, ls=ls, alpha=alpha, capstyle="round", zorder=2))
    ax.annotate("", xy=(x1, y1), xytext=(x1 - 0.011, y1),
                arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.17",
                                color=color, lw=max(lw * 0.65, 0.85), alpha=min(alpha + 0.25, 0.92),
                                shrinkA=0, shrinkB=0), zorder=3)


def _ribbon_card(ax: plt.Axes, x0: float, yc: float, w: float, h: float,
                 hdr_col: str, bay_col: str, title: str, sub: str,
                 icon_kind: str, ax_aspect: float):
    """Two-tone Saelens pointer ribbon card with organic biomedical mini-schematics."""
    y0, y1 = yc - h / 2.0, yc + h / 2.0
    ym = y0 + 0.58 * h
    tip_x = x0 + w
    sh_x = x0 + w - 0.016
    r_pad = 0.004

    full_poly = Polygon([
        (x0 + r_pad, y1), (sh_x, y1), (tip_x, yc), (sh_x, y0),
        (x0 + r_pad, y0), (x0, y0 + 0.012), (x0, y1 - 0.012),
    ], closed=True, facecolor=bay_col, edgecolor=hdr_col, lw=0.55, zorder=3)
    ax.add_patch(full_poly)

    hdr_poly = Polygon([
        (x0 + r_pad, y1), (sh_x, y1),
        (sh_x + (tip_x - sh_x) * ((y1 - ym) / (0.5 * h)), ym),
        (x0, ym), (x0, y1 - 0.012),
    ], closed=True, facecolor=hdr_col, edgecolor="none", zorder=4)
    ax.add_patch(hdr_poly)

    ax.text(x0 + 0.44 * w, 0.5 * (ym + y1), title, ha="center", va="center",
            fontsize=5.15, fontweight="bold", color="white", zorder=5)

    icx = x0 + 0.032
    icy = 0.5 * (y0 + ym)

    def _c(cx, cy, ry, **kw):
        ax.add_patch(Ellipse((cx, cy), width=2.0 * ry / ax_aspect, height=2.0 * ry, **kw))

    if icon_kind == "3core":
        # Organic H&E-pink tissue blob + 3 crisp ocean-blue cores + dashed triangle
        blob = Polygon([
            (icx - 0.018, icy - 0.022), (icx - 0.016, icy + 0.024),
            (icx - 0.004, icy + 0.036), (icx + 0.014, icy + 0.030),
            (icx + 0.020, icy + 0.004), (icx + 0.015, icy - 0.028),
            (icx - 0.003, icy - 0.035),
        ], closed=True, facecolor="#EAC4D5", edgecolor="#B57B97", lw=0.55, zorder=4)
        ax.add_patch(blob)
        pts3 = [(icx - 0.008, icy + 0.016), (icx + 0.010, icy + 0.009), (icx - 0.001, icy - 0.018)]
        ax.add_patch(Polygon(pts3, closed=True, fill=False, edgecolor=hdr_col, ls="--", lw=0.5, zorder=5))
        for px, py in pts3:
            _c(px, py, 0.0115, facecolor=hdr_col, edgecolor="white", lw=0.35, zorder=6)
    elif icon_kind == "2core":
        # Organic narrow H&E-pink fragment with 2 amber cores + vertical needle strip
        frag = Polygon([
            (icx - 0.019, icy - 0.028), (icx - 0.017, icy + 0.026),
            (icx - 0.004, icy + 0.034), (icx + 0.000, icy + 0.010),
            (icx - 0.003, icy - 0.012), (icx - 0.001, icy - 0.030),
        ], closed=True, facecolor="#EAC4D5", edgecolor="#B57B97", lw=0.50, zorder=4)
        ax.add_patch(frag)
        for px, py in [(icx - 0.010, icy + 0.014), (icx - 0.010, icy - 0.014)]:
            _c(px, py, 0.0105, facecolor=hdr_col, edgecolor="white", lw=0.32, zorder=6)
        ax.plot([icx + 0.0045, icx + 0.0045], [icy - 0.032, icy + 0.032], color="#CBD5E1", lw=0.45, zorder=4)
        ax.add_patch(Rectangle((icx + 0.009, icy - 0.028), 0.0055, 0.056,
                               facecolor=hdr_col, edgecolor="white", lw=0.3, zorder=6))
    elif icon_kind == "audit":
        xs_s = np.linspace(icx - 0.017, icx + 0.017, 28)
        ts = np.linspace(-2.1, 2.1, 28)
        ys_s = icy - 0.024 + 0.052 * np.exp(-0.5 * (ts + 0.35) ** 2)
        ax.fill_between(xs_s, icy - 0.024, ys_s, color="#A7E3CE", alpha=0.92, zorder=5)
        ax.plot(xs_s, ys_s, color=hdr_col, lw=0.9, zorder=6)
        ax.plot([icx - 0.018, icx + 0.018], [icy - 0.024, icy - 0.024], color="#64748B", lw=0.45, zorder=5)
        ax.plot([icx + 0.006, icx + 0.006], [icy - 0.028, icy + 0.028], color=COL_LOSS, lw=0.7, ls="--", zorder=7)
    elif icon_kind == "out":
        # Soft grey CT lesion silhouette with diagonal biopsy needle line
        _c(icx - 0.002, icy - 0.002, 0.030, facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.55, zorder=4)
        _c(icx - 0.001, icy - 0.001, 0.016, facecolor="#CBD5E1", edgecolor="#94A3B8", lw=0.4, ls="--", zorder=5)
        ax.plot([icx - 0.018, icx + 0.017], [icy + 0.028, icy - 0.022],
                color="#475569", lw=1.15, solid_capstyle="round", zorder=6)
        ax.plot([icx + 0.008, icx + 0.017], [icy - 0.009, icy - 0.022],
                color=COL_LOSS, lw=1.35, solid_capstyle="round", zorder=7)

    ax.text(x0 + 0.062, icy, sub, ha="left", va="center",
            fontsize=5.0, color=COL_MUTED if icon_kind == "out" else COL_INK, zorder=5)


def draw_panel_e_saelens(fig: plt.Figure, zf_fig: zipfile.ZipFile, zf_ext: zipfile.ZipFile):
    # --- Live-compute exact metrics ---
    ind = load_csv(zf_ext, "results/FEXT_INDIVIDUAL_PATIENT_COMPARISONS.csv")
    d2 = ind[(ind["scope"] == "STRICT") & (ind["pool"] == "1x") & (ind["design"].astype(str) == "2")]
    d3 = ind[(ind["scope"] == "STRICT") & (ind["pool"] == "1x") & (ind["design"].astype(str) == "3")]
    rd_3 = (d3["M3 geometric 0.5R"].mean() / d3["Random-feasible"].mean() - 1.0) * 100.0
    mc_3 = (d3["M3 geometric 0.5R"].mean() / d3["Maximum-coverage"].mean() - 1.0) * 100.0
    rd_2 = (d2["M3 geometric 0.5R"].mean() / d2["Random-feasible"].mean() - 1.0) * 100.0
    mc_2 = (d2["M3 geometric 0.5R"].mean() / d2["Maximum-coverage"].mean() - 1.0) * 100.0

    cen = load_csv(zf_fig, "source_data/Fig06a_morphology_selection_census.csv").copy()
    cen["area_mm2"] = cen["area"] * SPOT_AREA_MM2
    cen["edge_pct"] = cen["edge"] * 100.0
    cen["yield_pct"] = cen["strict"] / 128.0 * 100.0
    opt_y3 = float(cen[(cen["area_mm2"] >= 15.0) & (cen["edge_pct"] < 40.0)]["yield_pct"].mean())

    e1 = load_csv(zf_ext, "results/GSE268014_COHORT_GEOMETRY_EFFICIENCY.csv")
    e2 = load_csv(zf_ext, "results/GSE270678_COHORT_GEOMETRY_EFFICIENCY.csv")
    ef = pd.concat([e1, e2], ignore_index=True)
    ef2 = ef[(ef["design"] == 2) & (ef["pool"] == "1x")]
    pool_y2 = float(ef2["n_strict"].sum() / ef2["planned_anchors"].sum() * 100.0)

    ax_w, ax_h = 0.962, 0.326
    ax = fig.add_axes([0.020, 0.016, ax_w, ax_h])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax_aspect = (ax_w * FIG_W_MM) / (ax_h * FIG_H_MM)  # ~2.553

    ax.text(0.002, 0.988, "Research-use workflow and evidence summary",
            fontsize=7.2, ha="left", va="top", color=COL_INK)

    row_ys = [0.780, 0.568, 0.356, 0.144]
    row_h = 0.174

    # ------------------------------------------------------------------
    # LEFT: Biomedical Mini-Illustration Cards + Soft Translucent Flow Ribbons
    # ------------------------------------------------------------------
    # Node 1 — Real miniature H&E tissue thumbnail + dashed boundary mask
    b1x, b1y, b1w, b1h = 0.012, 0.380, 0.136, 0.300
    ax.add_patch(FancyBboxPatch(
        (b1x, b1y), b1w, b1h, boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.72, zorder=3,
    ))
    he_mini = np.asarray(Image.open(HE_DIR / "GSM8283904_hires.png").convert("RGB"), dtype=np.float32) / 255.0
    he_mini = np.clip(0.84 * he_mini + 0.16 * 1.0, 0.0, 1.0)
    h_im, w_im = he_mini.shape[:2]
    crop_sz = int(min(h_im, w_im) * 0.72)
    cy_im, cx_im = int(h_im * 0.49), int(w_im * 0.50)
    he_crop = he_mini[cy_im - crop_sz // 2:cy_im + crop_sz // 2,
                      cx_im - crop_sz // 2:cx_im + crop_sz // 2]
    ax_he = ax.inset_axes([b1x + 0.012, b1y + 0.118, b1w - 0.024, b1h - 0.136])
    ax_he.imshow(he_crop, origin="upper", aspect="auto")
    # Crisp dashed ocean-blue tissue boundary contour suggesting whole-section mask
    ax_he.add_patch(FancyBboxPatch(
        (0.09, 0.09), 0.82, 0.82, transform=ax_he.transAxes,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        fill=False, edgecolor="white", lw=1.6, alpha=0.85, zorder=4,
    ))
    ax_he.add_patch(FancyBboxPatch(
        (0.09, 0.09), 0.82, 0.82, transform=ax_he.transAxes,
        boxstyle="round,pad=0.0,rounding_size=0.18",
        fill=False, edgecolor=COL_05R, lw=0.95, ls="--", zorder=5,
    ))
    ax_he.set_xticks([])
    ax_he.set_yticks([])
    for sp in ax_he.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.45)

    ax.text(b1x + 0.5 * b1w, b1y + 0.060, "Whole-section\ntissue mask?",
            ha="center", va="center", fontsize=5.0, fontweight="bold",
            color="#1E293B", linespacing=1.15, zorder=5)

    # Node 2 — Miniature Area x Edge operating-zone graphic echoing Panel C
    b2x, b2y, b2w, b2h = 0.204, 0.568, 0.140, 0.275
    ax.add_patch(FancyBboxPatch(
        (b2x, b2y), b2w, b2h, boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#F4FBF8", edgecolor="#99D5C0", lw=0.72, zorder=3,
    ))
    ax_mg = ax.inset_axes([b2x + 0.018, b2y + 0.120, b2w - 0.036, b2h - 0.138])
    ax_mg.set_xlim(0.0, 1.0)
    ax_mg.set_ylim(0.0, 1.0)
    ax_mg.set_facecolor("white")
    # Soft warm marginal region (upper-left) & emerald optimal region (lower-right)
    ax_mg.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=BG_AMBER, alpha=0.38, edgecolor="none", zorder=0))
    ax_mg.add_patch(Rectangle((0.36, 0.0), 0.64, 0.52, facecolor=BG_GREEN, alpha=0.78, edgecolor="none", zorder=1))
    ax_mg.plot([0.36, 0.36], [0.0, 0.52], color=COL_MAXCOV, ls=":", lw=0.95, zorder=2)
    ax_mg.plot([0.36, 1.0], [0.52, 0.52], color=COL_MAXCOV, ls=":", lw=0.95, zorder=2)
    # Minimal representative dots echoing Panel C
    ax_mg.scatter([0.52, 0.68, 0.80, 0.89], [0.34, 0.24, 0.38, 0.15],
                  s=9, color=COL_05R, edgecolor="white", lw=0.25, zorder=3)
    ax_mg.scatter([0.16, 0.24], [0.76, 0.64],
                  s=11, marker="^", color=COL_SBS, edgecolor="white", lw=0.25, zorder=3)
    ax_mg.set_xticks([])
    ax_mg.set_yticks([])
    ax_mg.spines["top"].set_visible(False)
    ax_mg.spines["right"].set_visible(False)
    ax_mg.spines["left"].set_color("#64748B")
    ax_mg.spines["bottom"].set_color("#64748B")
    ax_mg.spines["left"].set_linewidth(0.55)
    ax_mg.spines["bottom"].set_linewidth(0.55)
    ax_mg.set_ylabel("Edge", fontsize=5.0, color=COL_MUTED, labelpad=1.0)
    ax_mg.set_xlabel("Area", fontsize=5.0, color=COL_MUTED, labelpad=0.8)

    ax.text(b2x + 0.5 * b2w, b2y + 0.058, "Area ≥ 15 mm² &\nEdge < 40%?",
            ha="center", va="center", fontsize=5.0, fontweight="bold",
            color=FG_GREEN, linespacing=1.15, zorder=5)

    # Soft translucent Bezier flow ribbons
    rib_x0 = 0.404
    _bezier_arrow(ax, b1x + b1w, b1y + 0.72 * b1h, b2x, b2y + 0.52 * b2h,
                  color="#64748B", lw=1.75, alpha=0.58)
    ax.text(0.175, 0.674, "Yes", ha="center", va="center", fontsize=5.0, fontweight="bold",
            color="#334155", bbox=dict(facecolor="white", edgecolor="none", pad=0.7), zorder=6)

    _bezier_arrow(ax, b2x + b2w, b2y + 0.66 * b2h, rib_x0, row_ys[0],
                  color=COL_05R, lw=1.95, alpha=0.62)
    ax.text(0.372, 0.772, "Yes", ha="center", va="center", fontsize=5.0, fontweight="bold",
            color=FG_BLUE, bbox=dict(facecolor="white", edgecolor="none", pad=0.7), zorder=6)

    _bezier_arrow(ax, b2x + b2w, b2y + 0.28 * b2h, rib_x0, row_ys[1],
                  color=COL_SBS, lw=1.95, alpha=0.62)
    ax.text(0.372, 0.590, "No", ha="center", va="center", fontsize=5.0, fontweight="bold",
            color=FG_AMBER, bbox=dict(facecolor="white", edgecolor="none", pad=0.7), zorder=6)

    _bezier_arrow(ax, b1x + b1w, b1y + 0.42 * b1h, rib_x0, row_ys[2],
                  color=COL_MAXCOV, lw=1.75, alpha=0.58)
    ax.text(0.276, 0.415, "Ref. Visium + weights", ha="center", va="center", fontsize=5.0,
            fontweight="bold", color=FG_GREEN,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=6)

    _bezier_arrow(ax, b1x + b1w, b1y + 0.16 * b1h, rib_x0, row_ys[3],
                  color="#94A3B8", lw=1.55, ls="--", alpha=0.68)
    ax.text(0.268, 0.195, "No mask (CT / US)", ha="center", va="center", fontsize=5.0,
            color=COL_MUTED, bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=6)

    # ------------------------------------------------------------------
    # CENTER: Saelens Two-Tone Pointer Ribbon Cards
    # ------------------------------------------------------------------
    ribbon_specs = [
        (COL_05R, "#EAF4FA", "3-core VB-0.5R", "Biobank / FFPE", "3core"),
        ("#D98A00", "#FEF6E4", "2-core / Strip", "Small / frag.", "2core"),
        (COL_MAXCOV, "#E8F7F2", "Biomarker audit", "SIR & rank", "audit"),
        (COL_RAND, "#F1F5F9", "In vivo biopsy", "No mask", "out"),
    ]
    for yc, (hcol, bcol, rtitle, rsub, ikind) in zip(row_ys, ribbon_specs):
        _ribbon_card(ax, rib_x0, yc, 0.174, row_h, hcol, bcol, rtitle, rsub, ikind, ax_aspect)

    # ------------------------------------------------------------------
    # RIGHT: Tiled Rating Heatmap (Figures 1-5 Okabe-Ito Pastel Tints)
    # ------------------------------------------------------------------
    col_edges = [0.596, 0.666, 0.736, 0.806, 0.866, 0.926, 0.996]
    col_names = ["vs Random", "vs Max-Cov", "Yield", "Zero RNA", "CPU", "Evidence"]
    for j, cname in enumerate(col_names):
        cx = 0.5 * (col_edges[j] + col_edges[j + 1])
        ax.text(cx, 0.900, cname, ha="center", va="center",
                fontsize=5.05, fontweight="bold", color=COL_INK)

    heatmap_rows = [
        [
            (f"{rd_3:+.1f}%", BG_BLUE, FG_BLUE, True),
            (f"{mc_3:+.1f}%", BG_BLUE, FG_BLUE, True),
            (f"{opt_y3:.0f}% reg.", BG_GREEN, FG_GREEN, True),
            ("Yes", BG_BLUE, FG_BLUE, True),
            ("10–14 s", BG_BLUE, FG_BLUE, False),
            ("External eval.", BG_GREEN, FG_GREEN, True),
        ],
        [
            (f"{rd_2:+.1f}%", BG_BLUE, FG_BLUE, True),
            (f"{mc_2:+.1f}%", BG_AMBER, FG_AMBER, False),
            (f"{pool_y2:.0f}% pool", BG_AMBER, FG_AMBER, False),
            ("Yes", BG_BLUE, FG_BLUE, True),
            ("10–14 s", BG_BLUE, FG_BLUE, False),
            ("Boundary", BG_AMBER, FG_AMBER, True),
        ],
        [
            ("—", BG_NEUT, FG_NEUT, False),
            ("—", BG_NEUT, FG_NEUT, False),
            ("100%", BG_BLUE, FG_BLUE, True),
            ("Ref. only", BG_AMBER, FG_AMBER, False),
            ("< 5 s", BG_BLUE, FG_BLUE, False),
            ("External eval.", BG_GREEN, FG_GREEN, True),
        ],
        [
            ("—", BG_NEUT, FG_NEUT, False),
            ("—", BG_NEUT, FG_NEUT, False),
            ("—", BG_NEUT, FG_NEUT, False),
            ("No mask", BG_CORAL, FG_CORAL, False),
            ("—", BG_NEUT, FG_NEUT, False),
            ("Out of scope", BG_CORAL, FG_CORAL, True),
        ],
    ]

    for ri, (yc, rcells) in enumerate(zip(row_ys, heatmap_rows)):
        for j, (txt, bg, fg, is_b) in enumerate(rcells):
            x_l, x_r = col_edges[j], col_edges[j + 1]
            ax.add_patch(Rectangle(
                (x_l, yc - 0.5 * row_h), x_r - x_l, row_h,
                facecolor=bg, edgecolor="white", lw=1.4, zorder=3,
            ))
            ax.text(0.5 * (x_l + x_r), yc, txt, ha="center", va="center",
                    fontsize=5.0,
                    fontweight="bold" if is_b else "normal", color=fg, zorder=4)

    # Sleek 1-line horizontal Scorecard key directly beneath the 6-column heatmap
    key_strip = [
        (0.592, BG_BLUE, FG_BLUE, "Strong gain"),
        (0.694, BG_GREEN, FG_GREEN, "External eval."),
        (0.808, BG_AMBER, FG_AMBER, "Boundary"),
        (0.896, BG_CORAL, FG_CORAL, "Out of scope"),
    ]
    for kx, kbg, kfg, klbl in key_strip:
        ax.add_patch(Rectangle((kx, 0.011), 0.015, 0.030, facecolor=kbg, edgecolor="none", zorder=4))
        ax.text(kx + 0.020, 0.026, klbl, ha="left", va="center", fontsize=5.0, color=kfg, zorder=4)

    fig.text(0.010, 0.354, "E", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FIG_ZIP) as zf_fig, zipfile.ZipFile(FEXT_ZIP) as zf_ext:
        draw_panel_a_strip(fig, zf_fig)
        draw_panel_b_dumbbell(fig, zf_ext)
        draw_panel_c_phase(fig, zf_fig)
        draw_panel_d_relative_tails(fig, zf_ext)
        draw_panel_e_saelens(fig, zf_fig, zf_ext)

    stem = "Fig06_final"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
