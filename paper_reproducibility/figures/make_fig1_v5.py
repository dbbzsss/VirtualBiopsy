"""Simplified Nature-grade Figure 1 (v5) for VirtualBiopsy.

Targeted refinements over v4:
- Panel c: removes the empty-looking EMT CCC = 0.00 bar, keeps CCC in each
  square scatter subtitle, slightly enlarges the 3 true 1:1 concordance squares,
  and replaces the cramped dual bars with ONE clean spacious horizontal bar chart
  showing Pairwise patient-order reversal % (95% CI) vs 50% (chance).
- Panel d: simplifies the 6-color 5-track matrix into ultra-clean 2-color
  Nature minimalism (steel-teal Historical vs ocean-blue Frozen external,
  only two aligned numeric bar tracks: Sections & Patients, totals footer).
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Arc,
    Circle,
    ConnectionPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
FEXT_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_EXTERNAL_VALIDATION_REVIEW.zip"
HE_DIR = Path(os.environ.get("VB_HE_DIR", "data/he_assets"))
FIG_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM = 180.0
FIG_H_MM = 210.0

# Locked high-contrast colorblind-safe Nature palette
COL_05R = "#0072B2"       # Deep ocean blue (3-core 0.5R)
COL_05R_DK = "#0B3954"    # Deep navy
COL_STRIP = "#D55E00"     # Warm terracotta (0.8 x 4.0 mm needle strip)
COL_SINGLE = "#009E73"    # Sage emerald (single circular core r=1.01 mm)
COL_RAND = "#8C96A0"      # Clean neutral gray (Random-feasible)
COL_DISC = "#C0392B"      # Crisp crimson (discordant)
COL_DISC_BG = "#FBEAE8"   # Pale coral discordant quadrant tint
COL_INK = "#111111"
COL_MUTED = "#525C66"
COL_GRID = "#E6E9ED"

COL_HIST = "#5C8AA6"      # Muted steel-teal (historical cohorts)

# Unified cohort labels for ultra-clean 2-color Panel d
COHORT_NAMES = {
    "GSE307534": "Peng · LUAD",
    "GSE273378": "Steiner · LUAD",
    "GSE316274": "CMC · LUAD",
    "GSE210616": "TNBC · BRCA",
    "GSE283052": "CRC",
    "GSE278936": "Prostate",
    "GSE268014": "HNSCC",
    "GSE270678": "Gastric",
}

CORE_R1 = math.sqrt(3.2 / math.pi)          # 1.009253 mm
CORE_R3 = math.sqrt(3.2 / (3.0 * math.pi))  # 0.582692 mm

HIST_ORDER = [
    "GSE307534",
    "GSE273378",
    "GSE316274",
    "GSE210616",
    "GSE283052",
    "GSE278936",
]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.2,
    "axes.titleweight": "normal",
    "axes.labelsize": 7.7,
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
    "legend.fontsize": 6.8,
    "legend.frameon": False,
    "text.color": COL_INK,
    "svg.fonttype": "none",
    "pdf.fonttype": "42",
    "ps.fonttype": "42",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_csv(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(zf.read(f"source_data/{name}.csv")))


def organic_tumor_polygon(cx: float, cy: float, rx: float, ry: float, seed: int = 0, n: int = 240) -> np.ndarray:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    if seed == 0:
        r = 1.0 + 0.13 * np.sin(2 * th + 0.5) + 0.08 * np.cos(3 * th - 0.7) + 0.05 * np.sin(5 * th + 1.1)
    else:
        r = 1.0 + 0.12 * np.cos(2 * th - 0.3) + 0.09 * np.sin(3 * th + 0.9) + 0.04 * np.cos(4 * th - 0.4)
    return np.c_[cx + rx * r * np.cos(th), cy + ry * r * np.sin(th)]


# ---------------------------------------------------------------------------
# ROW 1: Panel a — Visual mechanism schematic
# ---------------------------------------------------------------------------
def draw_panel_a_schematic(fig: plt.Figure):
    ax = fig.add_axes([0.025, 0.748, 0.950, 0.214])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((0.6, 1.3), 98.8, 20.8, boxstyle="round,pad=0.3,rounding_size=1.2",
                                facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.7, zorder=0))

    # Scene 1: Spatial tumor heterogeneity
    s1_x, s1_y = 10.6, 11.4
    poly1 = organic_tumor_polygon(s1_x, s1_y, 7.2, 5.9, seed=0)
    path1 = MplPath(poly1)
    patch1 = PathPatch(path1, facecolor="none", edgecolor="#334155", lw=1.15, zorder=5)
    ax.add_patch(patch1)

    gx = np.linspace(s1_x - 9.0, s1_x + 9.0, 220)
    gy = np.linspace(s1_y - 7.5, s1_y + 7.5, 220)
    XX, YY = np.meshgrid(gx, gy)
    Z = (
        1.15 * np.exp(-((XX - (s1_x - 3.0)) ** 2 + (YY - (s1_y + 2.0)) ** 2) / 10.5)
        + 0.95 * np.exp(-((XX - (s1_x + 3.4)) ** 2 + (YY - (s1_y - 1.7)) ** 2) / 8.5)
        - 0.65 * np.exp(-((XX - (s1_x + 1.8)) ** 2 + (YY - (s1_y + 2.8)) ** 2) / 6.5)
        + 0.45 * np.exp(-((XX - (s1_x - 2.1)) ** 2 + (YY - (s1_y - 2.6)) ** 2) / 7.0)
    )
    het_cmap = LinearSegmentedColormap.from_list(
        "tumor_het", ["#F6E8C3", "#F4A582", "#C25975", "#5E3C99", "#2D1B4E"]
    )
    im1 = ax.imshow(Z, extent=[gx.min(), gx.max(), gy.min(), gy.max()], origin="lower",
                    cmap=het_cmap, interpolation="bilinear", alpha=0.93, zorder=2)
    im1.set_clip_path(patch1)
    cs1 = ax.contour(XX, YY, Z, levels=5, colors="white", linewidths=0.45, alpha=0.45, zorder=3)
    cs1.set_clip_path(patch1)

    ax.text(s1_x, 19.8, "Spatial tumor heterogeneity", ha="center", va="center",
            fontsize=7.65, fontweight="bold", color=COL_INK)
    ax.text(s1_x, 3.0, "Localized expression niches", ha="center", va="center",
            fontsize=6.8, color=COL_MUTED)

    ax.annotate("", xy=(22.0, 11.4), xytext=(19.2, 11.4),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.38",
                                color="#64748B", lw=1.0))

    # Scene 2: Equal-area sampling operators (3.2 mm²)
    s2_x = 35.4
    ax.text(s2_x, 19.8, "Equal-area sampling (3.2 mm²)", ha="center", va="center",
            fontsize=7.65, fontweight="bold", color=COL_INK)
    mini_specs = [
        (26.6, 12.1, "Needle strip", "0.8×4.0 mm", COL_STRIP, "strip"),
        (35.4, 12.1, "Single core", "r = 1.01 mm", COL_SINGLE, "single"),
        (44.2, 12.1, "3-core VB-0.5R", "r = 0.58 mm", COL_05R, "multi"),
    ]
    for mx, my, lbl, dim_s, col, kind in mini_specs:
        mpoly = organic_tumor_polygon(mx, my, 3.05, 2.65, seed=1)
        ax.add_patch(Polygon(mpoly, closed=True, facecolor="#E5E9EE", edgecolor="#64748B", lw=0.75, zorder=2))
        if kind == "strip":
            ang = math.radians(28)
            hw, hh = 0.42, 2.02
            corners = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
            rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            rc = corners @ rot.T + np.array([mx, my])
            ax.add_patch(Polygon(rc, closed=True, facecolor=mpl.colors.to_rgba(col, 0.30),
                                 edgecolor=col, lw=1.15, ls="--", zorder=4))
            tip_top = np.array([0, hh]) @ rot.T + np.array([mx, my])
            shaft_end = np.array([0, hh + 2.2]) @ rot.T + np.array([mx, my])
            ax.plot([tip_top[0], shaft_end[0]], [tip_top[1], shaft_end[1]],
                    color="#334155", lw=1.4, solid_capstyle="butt", zorder=5)
            ax.plot([shaft_end[0]], [shaft_end[1]], marker="s", markersize=2.5,
                    color="#334155", zorder=6)
        elif kind == "single":
            ax.add_patch(Circle((mx, my), 1.32, facecolor=mpl.colors.to_rgba(col, 0.25),
                                edgecolor=col, lw=1.2, ls="-.", zorder=4))
        else:
            for dx_c, dy_c in [(-1.05, -0.78), (1.10, -0.52), (0.05, 1.10)]:
                ax.add_patch(Circle((mx + dx_c, my + dy_c), 0.72,
                                    facecolor=mpl.colors.to_rgba(col, 0.32),
                                    edgecolor="white", lw=1.1, zorder=4))
                ax.add_patch(Circle((mx + dx_c, my + dy_c), 0.72,
                                    facecolor="none", edgecolor=col, lw=1.05, zorder=5))
        ax.text(mx, 7.6, lbl, ha="center", va="center", fontsize=6.55, fontweight="bold", color=col)
        ax.text(mx, 5.7, dim_s, ha="center", va="center", fontsize=6.3, color=COL_MUTED)
    ax.text(s2_x, 3.0, "Identical nominal capture area", ha="center", va="center",
            fontsize=6.8, color=COL_MUTED)

    ax.annotate("", xy=(51.0, 11.4), xytext=(48.2, 11.4),
                arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.38",
                                color="#64748B", lw=1.0))

    # Scene 3: Geometry-only 0.5R kernel matching
    s3_x, s3_y = 59.2, 11.4
    poly3 = organic_tumor_polygon(s3_x, s3_y, 6.9, 5.65, seed=0)
    path3 = MplPath(poly3)
    patch3 = PathPatch(path3, facecolor="none", edgecolor="#334155", lw=1.1, zorder=5)
    ax.add_patch(patch3)

    c3_pts = np.array([
        [s3_x - 2.5, s3_y - 1.65],
        [s3_x + 2.6, s3_y - 1.15],
        [s3_x - 0.1, s3_y + 2.35],
    ])
    gx3 = np.linspace(s3_x - 7.8, s3_x + 7.8, 220)
    gy3 = np.linspace(s3_y - 6.6, s3_y + 6.6, 220)
    XX3, YY3 = np.meshgrid(gx3, gy3)
    Kfield = sum(np.exp(-np.hypot(XX3 - px, YY3 - py) / 2.2) for px, py in c3_pts)
    Kfield = np.clip(Kfield, 0, 1.30)
    k_cmap = LinearSegmentedColormap.from_list("kblue", ["#EDF4F8", "#C2DFF2", "#59A1CF", "#0069A7"])
    im3 = ax.imshow(Kfield, extent=[gx3.min(), gx3.max(), gy3.min(), gy3.max()],
                    origin="lower", cmap=k_cmap, interpolation="bilinear", alpha=0.95, zorder=2)
    im3.set_clip_path(patch3)
    for px, py in c3_pts:
        circ_r = Circle((px, py), 2.1, fill=False, edgecolor="white", lw=0.65, ls=":", alpha=0.9, zorder=3)
        ax.add_patch(circ_r)
        circ_r.set_clip_path(patch3)
    for i1, i2 in [(0, 1), (1, 2), (2, 0)]:
        p_a, p_b = c3_pts[i1], c3_pts[i2]
        u = (p_b - p_a) / np.linalg.norm(p_b - p_a)
        ax.plot([p_a[0] + u[0] * 1.12, p_b[0] - u[0] * 1.12],
                [p_a[1] + u[1] * 1.12, p_b[1] - u[1] * 1.12],
                color="white", lw=0.85, ls="--", alpha=0.95, zorder=6)
    for idx_c, (px, py) in enumerate(c3_pts, 1):
        ax.add_patch(Circle((px, py), 1.02, facecolor=COL_05R, edgecolor="white", lw=1.2, zorder=7))
        ax.text(px, py, str(idx_c), ha="center", va="center", fontsize=6.6,
                fontweight="bold", color="white", zorder=8)

    ax.text(s3_x, 19.8, "VirtualBiopsy (VB-0.5R)", ha="center", va="center",
            fontsize=7.65, fontweight="bold", color=COL_05R_DK)
    ax.text(s3_x, 3.0, r"Mask kernel: $\exp(-d\,/\,0.5R)$", ha="center", va="center",
            fontsize=6.8, color=COL_MUTED)

    # Blinded padlock barrier
    bx = 70.2
    ax.plot([bx, bx], [4.2, 17.6], color="#94A3B8", ls="--", lw=1.05, zorder=4)
    ax.add_patch(Rectangle((bx - 1.05, 10.6), 2.1, 1.75, facecolor="#334155", edgecolor="white", lw=0.7, zorder=7))
    ax.add_patch(Arc((bx, 12.35), 1.25, 1.35, angle=0, theta1=0, theta2=180, color="#334155", lw=1.25, zorder=6))
    ax.scatter([bx], [11.42], s=6, color="white", zorder=8)
    ax.text(bx, 15.2, "No RNA", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5),
            zorder=8)

    # Scene 4: Sampling error density curves
    ax_d = fig.add_axes([0.722, 0.800, 0.228, 0.106])
    ax_d.set_facecolor("none")
    xs = np.linspace(-3.3, 3.3, 300)
    y_single = 0.29 * np.exp(-0.5 * ((xs - 0.55) / 1.18) ** 2)
    y_multi = 0.72 * np.exp(-0.5 * (xs / 0.48) ** 2)
    ax_d.fill_between(xs, 0, y_single, color=COL_STRIP, alpha=0.22, zorder=1)
    ax_d.plot(xs, y_single, color=COL_STRIP, lw=1.45, ls="--", zorder=2, label="Single-site")
    ax_d.fill_between(xs, 0, y_multi, color=COL_05R, alpha=0.28, zorder=3)
    ax_d.plot(xs, y_multi, color=COL_05R, lw=1.6, zorder=4, label="VirtualBiopsy")
    ax_d.axvline(0.0, color=COL_INK, ls=":", lw=1.0, zorder=5)
    ax_d.text(-0.18, 0.76, "Truth", ha="right", va="bottom",
              fontsize=6.3, color=COL_INK, fontweight="bold")
    ax_d.set_xlim(-3.2, 3.3)
    ax_d.set_ylim(0, 0.94)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.spines["left"].set_visible(False)
    ax_d.spines["bottom"].set_color("#475569")
    ax_d.spines["bottom"].set_linewidth(0.75)
    ax_d.legend(loc="upper right", bbox_to_anchor=(1.05, 1.00), fontsize=6.3,
                handlelength=1.15, handletextpad=0.3, labelspacing=0.25, frameon=False)

    ax.text(85.8, 19.8, "Sampling error vs full capture", ha="center", va="center",
            fontsize=7.65, fontweight="bold", color=COL_INK)
    ax.text(85.8, 3.0, "Score error (49 Hallmarks)", ha="center", va="center",
            fontsize=6.8, color=COL_MUTED)
    fig.text(0.014, 0.960, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def find_clean_geometries(mask_df: pd.DataFrame, exclude_centres: np.ndarray):
    t = mask_df[mask_df["in_tissue"].astype(bool)]
    pts = t[["x_mm", "y_mm"]].to_numpy(dtype=float)
    tree = cKDTree(pts)

    best_strip = None
    for cx, cy, ang_deg in [
        (5.25, 3.70, 90.0),
        (5.35, 3.60, 82.0),
        (3.55, 5.45, 0.0),
        (3.50, 1.05, 0.0),
    ]:
        ang = math.radians(ang_deg)
        c_a, s_a = math.cos(ang), math.sin(ang)
        d = pts - np.array([cx, cy])
        u = d[:, 0] * c_a + d[:, 1] * s_a
        v = -d[:, 0] * s_a + d[:, 1] * c_a
        inside = (np.abs(u) <= 2.0) & (np.abs(v) <= 0.4)
        n_in = int(inside.sum())
        if n_in >= 320:
            dist_c = np.min([np.linalg.norm(pts[inside] - ec, axis=1).min() for ec in exclude_centres])
            score = (n_in >= 340) * 100 + dist_c * 10
            if best_strip is None or score > best_strip[0]:
                best_strip = (score, cx, cy, ang_deg, n_in)

    best_single = None
    gx = np.linspace(float(pts[:, 0].min()) + 1.0, float(pts[:, 0].max()) - 1.0, 25)
    gy = np.linspace(float(pts[:, 1].min()) + 1.0, float(pts[:, 1].max()) - 1.0, 25)
    scx, scy, sang = best_strip[1], best_strip[2], best_strip[3]
    for cx in gx:
        for cy in gy:
            n_in = len(tree.query_ball_point([cx, cy], CORE_R1))
            if n_in < 340:
                continue
            d_c = float(np.min(np.linalg.norm(exclude_centres - np.array([cx, cy]), axis=1)))
            ang = math.radians(sang)
            du = (cx - scx) * math.cos(ang) + (cy - scy) * math.sin(ang)
            dv = -(cx - scx) * math.sin(ang) + (cy - scy) * math.cos(ang)
            d_strip = math.hypot(max(0.0, abs(du) - 2.0), max(0.0, abs(dv) - 0.4))
            min_sep = min(d_c - (CORE_R1 + CORE_R3), d_strip - CORE_R1)
            if best_single is None or min_sep > best_single[0]:
                best_single = (min_sep, cx, cy, n_in)

    return best_strip, best_single


def draw_pixel_scalebar(ax: plt.Axes, x0: float, x1: float, y0: float, y1: float,
                        px_len: float, label: str, pad_x: float = 0.048, pad_y: float = 0.058):
    w = x1 - x0
    h = y0 - y1
    bx0 = x0 + pad_x * w
    bx1 = bx0 + px_len
    by = y0 - pad_y * h
    pill_px = 0.025 * w
    ax.add_patch(FancyBboxPatch(
        (bx0 - pill_px, by - 0.068 * h),
        (bx1 - bx0) + 2 * pill_px,
        0.105 * h,
        boxstyle="round,pad=0.0,rounding_size=" + str(0.015 * h),
        facecolor="white", edgecolor="none", alpha=0.88, zorder=11,
    ))
    ax.plot([bx0, bx1], [by, by], color=COL_INK, lw=1.7, solid_capstyle="butt", zorder=12)
    ax.text((bx0 + bx1) / 2.0, by - 0.018 * h, label,
            ha="center", va="bottom", fontsize=6.45, fontweight="bold", color=COL_INK, zorder=12)


# ---------------------------------------------------------------------------
# ROW 2: Panel b — Real H&E (b1, b2, b3) + Real measured 49-Hallmark MSE (b4)
# ---------------------------------------------------------------------------
def draw_panel_b_he_and_mse(fig: plt.Figure, zf: zipfile.ZipFile):
    he_img = Image.open(HE_DIR / "GSM8283897_hires.png").convert("RGB")
    he_arr = np.asarray(he_img)
    he_soft = np.asarray(ImageEnhance.Brightness(ImageEnhance.Color(he_img).enhance(0.76)).enhance(1.07))

    sf = json.loads((HE_DIR / "GSM8283897_scalefactors.json").read_text(encoding="utf-8"))
    hires_s = float(sf["tissue_hires_scalef"])
    spot_r_px = float(sf["spot_diameter_fullres"]) * hires_s / 2.0

    tp = pd.read_csv(
        HE_DIR / "GSM8283897_tissue_positions.csv",
        header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    )
    mask_df = load_csv(zf, "Fig01c_example_mask")
    fp_df = load_csv(zf, "Fig01c_example_footprint_0p5R")
    cen_df = load_csv(zf, "Fig01c_example_centres").sort_values("core").reset_index(drop=True)

    mask_df["array_col"] = np.rint(mask_df["x_mm"] / 0.05).astype(int)
    mask_df["array_row"] = np.rint(mask_df["y_mm"] / (0.05 * math.sqrt(3.0))).astype(int)
    merged = mask_df.merge(tp, on=["array_row", "array_col"], how="inner", suffixes=("_mask", "_tp"))
    assert len(merged) == 4992 and (merged["in_tissue_mask"].astype(int) == merged["in_tissue_tp"].astype(int)).all()

    px_x = merged["pxl_col"].to_numpy(dtype=float) * hires_s
    px_y = merged["pxl_row"].to_numpy(dtype=float) * hires_s
    X = np.c_[merged["x_mm"].to_numpy(dtype=float), merged["y_mm"].to_numpy(dtype=float), np.ones(len(merged))]
    ax_coef, *_ = np.linalg.lstsq(X, px_x, rcond=None)
    ay_coef, *_ = np.linalg.lstsq(X, px_y, rcond=None)
    px_per_mm = 0.5 * (math.hypot(ax_coef[0], ay_coef[0]) + math.hypot(ax_coef[1], ay_coef[1]))

    def mm_to_px(xy_mm: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy_mm)
        Xa = np.c_[xy[:, 0], xy[:, 1], np.ones(len(xy))]
        return np.c_[Xa @ ax_coef, Xa @ ay_coef]

    in_t = merged[merged["in_tissue_mask"].astype(bool)]
    tx_px = in_t["pxl_col"].to_numpy(dtype=float) * hires_s
    ty_px = in_t["pxl_row"].to_numpy(dtype=float) * hires_s
    pad_px = 78.0
    cx0, cx1 = max(0, float(tx_px.min()) - pad_px), min(he_arr.shape[1], float(tx_px.max()) + pad_px)
    cy0, cy1 = max(0, float(ty_px.min()) - pad_px), min(he_arr.shape[0], float(ty_px.max()) + pad_px)
    span = max(cx1 - cx0, cy1 - cy0)
    mid_x, mid_y = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    bx0, bx1 = mid_x - span / 2.0, mid_x + span / 2.0
    by0, by1 = mid_y + span / 2.0, mid_y - span / 2.0

    # 4 tightly balanced subpanels spanning 180 mm width
    y_r2 = 0.492
    h_r2 = 0.194
    w_img = 0.198
    ax_b1 = fig.add_axes([0.036, y_r2, w_img, h_r2])
    ax_b2 = fig.add_axes([0.246, y_r2, w_img, h_r2])
    ax_b3 = fig.add_axes([0.464, y_r2, w_img, h_r2])
    ax_b4 = fig.add_axes([0.736, y_r2 + 0.008, 0.232, h_r2 - 0.016])

    # b1: Raw H&E
    ax_b1.imshow(he_arr, origin="upper")
    ax_b1.set_xlim(bx0, bx1)
    ax_b1.set_ylim(by0, by1)
    ax_b1.set_aspect("equal")
    ax_b1.set_xticks([])
    ax_b1.set_yticks([])
    for sp in ax_b1.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.75)
    draw_pixel_scalebar(ax_b1, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm")
    ax_b1.set_title("H&E histology (GSM8283897)", fontsize=7.6, pad=5)

    # b2: Multi-geometry equal-area overlays
    ax_b2.imshow(he_soft, origin="upper")
    c3_mm = cen_df[["x_mm", "y_mm"]].to_numpy(dtype=float)
    best_strip, best_single = find_clean_geometries(mask_df, c3_mm)

    _, scx, scy, sang_deg, _ = best_strip
    ang = math.radians(sang_deg)
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    rect_mm = np.array([[-2.0, -0.4], [2.0, -0.4], [2.0, 0.4], [-2.0, 0.4]]) @ rot.T + np.array([scx, scy])
    rect_px = mm_to_px(rect_mm)
    ax_b2.add_patch(Polygon(rect_px, closed=True, facecolor=mpl.colors.to_rgba(COL_STRIP, 0.14),
                            edgecolor="white", lw=2.1, zorder=5))
    ax_b2.add_patch(Polygon(rect_px, closed=True, facecolor="none",
                            edgecolor=COL_STRIP, lw=1.3, ls="--", zorder=6))

    _, gcx, gcy, _ = best_single
    g_px = mm_to_px(np.array([[gcx, gcy]]))[0]
    ax_b2.add_patch(Circle(g_px, CORE_R1 * px_per_mm,
                           facecolor=mpl.colors.to_rgba(COL_SINGLE, 0.13),
                           edgecolor="white", lw=2.1, zorder=5))
    ax_b2.add_patch(Circle(g_px, CORE_R1 * px_per_mm,
                           facecolor="none", edgecolor=COL_SINGLE, lw=1.3, ls="-.", zorder=6))

    c3_px = mm_to_px(c3_mm)
    for px_pt, lbl_c in zip(c3_px, ["C1", "C2", "C3"]):
        ax_b2.add_patch(Circle(px_pt, CORE_R3 * px_per_mm,
                               facecolor=mpl.colors.to_rgba(COL_05R, 0.18),
                               edgecolor="white", lw=2.2, zorder=7))
        ax_b2.add_patch(Circle(px_pt, CORE_R3 * px_per_mm,
                               facecolor="none", edgecolor=COL_05R, lw=1.3, zorder=8))
        ax_b2.text(px_pt[0], px_pt[1], lbl_c, ha="center", va="center",
                   fontsize=6.2, fontweight="bold", color="white",
                   bbox=dict(boxstyle="round,pad=0.14", facecolor=COL_05R, edgecolor="white", lw=0.5),
                   zorder=9)

    zoom_idx = 1
    zx, zy = c3_px[zoom_idx]
    zhalf = 0.78 * px_per_mm
    ax_b2.add_patch(Rectangle((zx - zhalf, zy - zhalf), 2 * zhalf, 2 * zhalf,
                              fill=False, edgecolor="#111111", lw=1.0, ls="--", zorder=10))
    ax_b2.set_xlim(bx0, bx1)
    ax_b2.set_ylim(by0, by1)
    ax_b2.set_aspect("equal")
    ax_b2.set_xticks([])
    ax_b2.set_yticks([])
    for sp in ax_b2.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.75)
    draw_pixel_scalebar(ax_b2, bx0, bx1, by0, by1, px_per_mm * 1.0, "1 mm")
    ax_b2.set_title("Equal-area layouts (3.2 mm²)", fontsize=7.6, pad=5)

    # b3: Magnified C2 inset on real H&E + Visium spots
    ax_b3.imshow(he_arr, origin="upper")
    fp_ids = set(fp_df["global_ordinal"].astype(int).tolist())
    for row in in_t.itertuples():
        sx = float(row.pxl_col) * hires_s
        sy = float(row.pxl_row) * hires_s
        if abs(sx - zx) > zhalf + spot_r_px * 2 or abs(sy - zy) > zhalf + spot_r_px * 2:
            continue
        if int(row.ordinal) in fp_ids:
            ax_b3.add_patch(Circle((sx, sy), spot_r_px,
                                   facecolor=mpl.colors.to_rgba(COL_05R, 0.22),
                                   edgecolor=COL_05R, lw=0.62, zorder=5))
        else:
            ax_b3.add_patch(Circle((sx, sy), spot_r_px,
                                   facecolor="none", edgecolor="#FFFFFF", lw=0.40, alpha=0.55, zorder=3))
    ax_b3.add_patch(Circle((zx, zy), CORE_R3 * px_per_mm,
                           facecolor="none", edgecolor="white", lw=2.3, zorder=7))
    ax_b3.add_patch(Circle((zx, zy), CORE_R3 * px_per_mm,
                           facecolor="none", edgecolor=COL_05R, lw=1.3, zorder=8))
    ax_b3.set_xlim(zx - zhalf, zx + zhalf)
    ax_b3.set_ylim(zy + zhalf, zy - zhalf)
    ax_b3.set_aspect("equal")
    ax_b3.set_xticks([])
    ax_b3.set_yticks([])
    for sp in ax_b3.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#111111")
        sp.set_linewidth(0.85)
    draw_pixel_scalebar(ax_b3, zx - zhalf, zx + zhalf, zy + zhalf, zy - zhalf,
                        px_per_mm * 0.2, "200 µm", pad_x=0.085, pad_y=0.072)
    ax_b3.set_title("C2 inset: Visium spots", fontsize=7.6, pad=5)

    fig.add_artist(ConnectionPatch(
        xyA=(zx + zhalf, zy - zhalf), coordsA=ax_b2.transData,
        xyB=(0.0, 1.0), coordsB=ax_b3.transAxes,
        color="#475569", lw=0.72, ls="--", zorder=20,
    ))
    fig.add_artist(ConnectionPatch(
        xyA=(zx + zhalf, zy + zhalf), coordsA=ax_b2.transData,
        xyB=(0.0, 0.0), coordsB=ax_b3.transAxes,
        color="#475569", lw=0.72, ls="--", zorder=20,
    ))

    # Compact legend cleanly under b1-b3
    h_b = [
        Line2D([0], [0], color=COL_STRIP, lw=1.4, ls="--", label="Strip 0.8×4 mm"),
        Line2D([0], [0], color=COL_SINGLE, lw=1.4, ls="-.", label="Single r=1.01 mm"),
        Line2D([0], [0], marker="o", linestyle="", markersize=4.6,
               markerfacecolor=mpl.colors.to_rgba(COL_05R, 0.25), markeredgecolor=COL_05R, lw=1.1,
               label="3-core VB-0.5R"),
        Line2D([0], [0], marker="o", linestyle="", markersize=3.8,
               markerfacecolor=mpl.colors.to_rgba(COL_05R, 0.25), markeredgecolor=COL_05R, lw=0.65,
               label="Spot (~65 µm)"),
    ]
    fig.legend(handles=h_b, loc="upper center", bbox_to_anchor=(0.350, 0.478),
               ncol=4, fontsize=6.4, handlelength=1.2, handletextpad=0.3, columnspacing=0.95)

    # b4: REAL measured 49-Hallmark MSE on THIS exact GSM8283897 slide!
    with zipfile.ZipFile(FEXT_ZIP) as fz:
        npz = np.load(io.BytesIO(fz.read("score_only_derivatives/GSM8283897.npz")), allow_pickle=True)
        mse49 = npz["mse49"]         # (pool=2, op=3, ep=128, arm=4)
        st = npz["geometry_status"]  # arm 0=Random, 1=MaxCov, 2=SBS, 3=0.5R

    rng = np.random.default_rng(7)
    positions, data_all, cols_all = [], [], []
    means_rand, means_05r = [], []
    x_centers = [0.0, 1.45, 2.90]
    counts_n = []
    for op_i, xc in enumerate(x_centers):
        valid = (st[0, op_i] == 0).all(axis=1)
        counts_n.append(int(valid.sum()))
        v_rand = mse49[0, op_i, valid, 0]
        v_05r = mse49[0, op_i, valid, 3]
        means_rand.append(float(np.mean(v_rand)))
        means_05r.append(float(np.mean(v_05r)))

        for off, vals, col in [(-0.24, v_rand, COL_RAND), (0.24, v_05r, COL_05R)]:
            pos = xc + off
            positions.append(pos)
            data_all.append(vals)
            cols_all.append(col)
            jit = rng.uniform(-0.11, 0.11, size=len(vals))
            ax_b4.scatter(pos + jit, np.clip(vals, 0, 1.42), s=5.5, color=col,
                          alpha=0.35, linewidths=0, zorder=2, rasterized=True)

    bp = ax_b4.boxplot(
        data_all, positions=positions, widths=0.34, patch_artist=True,
        showfliers=False, zorder=3,
        medianprops=dict(color=COL_INK, lw=1.1),
        whiskerprops=dict(color="#475569", lw=0.75),
        capprops=dict(color="#475569", lw=0.75),
        boxprops=dict(lw=0.75),
    )
    for patch, col in zip(bp["boxes"], cols_all):
        patch.set_facecolor(mpl.colors.to_rgba(col, 0.25))
        patch.set_edgecolor(col)

    # Trend line connecting mean 0.5R MSE across 1 -> 2 -> 3 cores!
    xs_05r = [xc + 0.24 for xc in x_centers]
    ax_b4.plot(xs_05r, means_05r, color=COL_05R_DK, lw=1.25, zorder=5)
    ax_b4.scatter(xs_05r, means_05r, s=22, marker="D", color=COL_05R_DK,
                  edgecolor="white", lw=0.5, zorder=6)
    xs_rd = [xc - 0.24 for xc in x_centers]
    ax_b4.scatter(xs_rd, means_rand, s=20, marker="D", color="#475569",
                  edgecolor="white", lw=0.5, zorder=6)

    for xc, m0, m3 in zip(x_centers, means_rand, means_05r):
        y_lbl = m3 + 0.11 if xc == 0.0 else (m3 + 0.17 if xc == 1.45 else m3 + 0.19)
        ax_b4.text(xc + 0.24, y_lbl, f"{m3:.2f}", ha="center", va="bottom", fontsize=6.35,
                   fontweight="bold", color=COL_05R_DK,
                   bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
                   zorder=8)

    ax_b4.set_xticks(x_centers)
    ax_b4.set_xticklabels([f"1 core\n(n={counts_n[0]})", f"2 cores\n(n={counts_n[1]})", f"3 cores\n(n={counts_n[2]})"],
                          fontsize=6.55)
    ax_b4.set_ylim(-0.02, 1.38)
    ax_b4.set_yticks([0.0, 0.4, 0.8, 1.2])
    ax_b4.yaxis.grid(True, color=COL_GRID, lw=0.55, zorder=0)
    ax_b4.set_ylabel("49-program MSE", fontsize=7.5, labelpad=2)
    ax_b4.set_title("GSM8283897 measured MSE", fontsize=7.6, pad=5)
    ax_b4.legend(handles=[
        Line2D([0], [0], color=COL_RAND, lw=4, alpha=0.55, label="Random"),
        Line2D([0], [0], color=COL_05R, lw=4, alpha=0.65, label="VB-0.5R"),
        Line2D([0], [0], marker="D", linestyle="", markersize=3.8, color=COL_05R_DK, label="Mean"),
    ], loc="upper right", fontsize=6.3, handlelength=0.9, columnspacing=0.7, handletextpad=0.3, frameon=False)

    fig.text(0.014, 0.703, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)
    # Tiny subtle divider inside Row 2 visually separating H&E trio from b4 quantitative readout
    fig.add_artist(Line2D([0.677, 0.677], [0.490, 0.694], color="#E2E8F0", lw=0.75, transform=fig.transFigure))


# ---------------------------------------------------------------------------
# ROW 3 LEFT: Panel c — Nature Cancer ORACLE-style concordance quadrant scatters
# ---------------------------------------------------------------------------
def draw_panel_c_quadrants(fig: plt.Figure, zf: zipfile.ZipFile):
    ranks = load_csv(zf, "Fig01b_needle_core_patient_ranks")
    agree = load_csv(zf, "Fig01b_needle_core_agreement")
    sigs = [
        ("HALLMARK_E2F", "E2F targets"),
        ("HALLMARK_EMT", "EMT"),
        ("HALLMARK_ANDROGEN_RESPONSE", "Androgen resp."),
    ]
    w_sq = 0.140
    h_sq = w_sq * (FIG_W_MM / FIG_H_MM)  # EXACT 1:1 physical square -> 45 deg y=x!
    gap = 0.042
    x0 = 0.064
    y_sq = 0.240

    for i, (sig, label) in enumerate(sigs):
        ax = fig.add_axes([x0 + i * (w_sq + gap), y_sq, w_sq, h_sq])
        df = ranks[ranks["signature"] == sig].copy()
        row_a = agree[agree["signature"] == sig].iloc[0]
        ccc = float(row_a["Lin_CCC"])

        b_vals = df["B"].to_numpy(dtype=float)
        r_vals = df["R"].to_numpy(dtype=float)
        mb = float(np.median(b_vals))
        mr = float(np.median(r_vals))
        disc = (b_vals >= mb) != (r_vals >= mr)
        n_disc = int(disc.sum())

        lo = min(float(b_vals.min()), float(r_vals.min()))
        hi = max(float(b_vals.max()), float(r_vals.max()))
        pad = 0.10 * (hi - lo)
        lim0, lim1 = lo - pad, hi + pad

        # Pale coral shading on discordant quadrants Q2 & Q4
        ax.add_patch(Rectangle((lim0, mr), mb - lim0, lim1 - mr,
                               facecolor=COL_DISC_BG, edgecolor="none", zorder=0))
        ax.add_patch(Rectangle((mb, lim0), lim1 - mb, mr - lim0,
                               facecolor=COL_DISC_BG, edgecolor="none", zorder=0))

        ax.plot([lim0, lim1], [lim0, lim1], color="#64748B", ls="--", lw=0.85, zorder=1)
        ax.axvline(mb, color="#94A3B8", ls=":", lw=0.75, zorder=1)
        ax.axhline(mr, color="#94A3B8", ls=":", lw=0.75, zorder=1)

        ax.scatter(b_vals[~disc], r_vals[~disc], s=19, color=COL_05R,
                   edgecolor="white", lw=0.4, alpha=0.92, zorder=3)
        ax.scatter(b_vals[disc], r_vals[disc], s=21, marker="s", color=COL_DISC,
                   edgecolor="white", lw=0.4, alpha=0.92, zorder=4)

        ax.text(0.05, 0.95, f"{n_disc}/24\ndisc.", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.15, color=COL_DISC, fontweight="bold",
                linespacing=1.02)

        ax.set_xlim(lim0, lim1)
        ax.set_ylim(lim0, lim1)
        ax.set_aspect("equal", adjustable="box")
        ax.locator_params(axis="both", nbins=4)
        ax.tick_params(labelsize=6.6, pad=2)
        ax.set_xlabel("Core biopsy", fontsize=7.0, labelpad=2)
        if i == 0:
            ax.set_ylabel("Resection", fontsize=7.3, labelpad=2)
        ax.set_title(label, fontsize=7.6, pad=12, loc="center", fontweight="bold")
        ax.text(0.5, 1.02, f"CCC = {ccc:.2f}", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6.45, color=COL_MUTED)

    # ONE clean, spacious horizontal bar chart: Pairwise patient-order reversal % (95% CI)
    sig_names = [("HALLMARK_E2F", "E2F"), ("HALLMARK_EMT", "EMT"), ("HALLMARK_ANDROGEN_RESPONSE", "Androgen")]
    ax_s = fig.add_axes([0.132, 0.082, 0.398, 0.092])
    for yi, (sg, slbl) in enumerate(sig_names[::-1]):
        ra = agree[agree["signature"] == sg].iloc[0]
        fl_v = float(ra["strict_order_flip"]) * 100.0
        fl_l = float(ra["strict_order_flip_ci_lo"]) * 100.0
        fl_h = float(ra["strict_order_flip_ci_hi"]) * 100.0
        ax_s.barh([yi], [fl_v], height=0.56, color=COL_DISC, alpha=0.80, zorder=2)
        ax_s.plot([fl_l, fl_h], [yi, yi], color=COL_INK, lw=1.05, zorder=3)
        ax_s.plot([fl_l, fl_l], [yi - 0.12, yi + 0.12], color=COL_INK, lw=0.9, zorder=3)
        ax_s.plot([fl_h, fl_h], [yi - 0.12, yi + 0.12], color=COL_INK, lw=0.9, zorder=3)
        ax_s.text(fl_h + 1.6, yi, f"{fl_v:.1f}%", va="center", ha="left",
                  fontsize=6.8, fontweight="bold", color=COL_INK)

    ax_s.axvline(50.0, color="#475569", lw=0.95, ls="--", zorder=4)
    ax_s.text(51.0, 2.50, "50% (chance)", ha="left", va="bottom",
              fontsize=6.35, color="#475569")
    ax_s.set_yticks([0, 1, 2])
    ax_s.set_yticklabels(["Androgen", "EMT", "E2F"], fontsize=7.0)
    ax_s.set_xlim(0, 72)
    ax_s.set_ylim(-0.55, 2.60)
    ax_s.set_xticks([0, 20, 40, 60])
    ax_s.tick_params(axis="x", labelsize=6.7)
    ax_s.set_title("Pairwise order reversal % (95% CI)",
                   fontsize=7.3, loc="left", pad=4, fontweight="bold", color=COL_INK)
    ax_s.xaxis.grid(True, color=COL_GRID, lw=0.55, zorder=0)

    fig.text(x0, 0.415, "Biopsy–resection concordance (GSE72220, Prostate, n = 24)",
             fontsize=7.35, fontweight="bold", ha="left", va="bottom", color=COL_INK)
    h_c = [
        Line2D([0], [0], marker="o", linestyle="", markersize=4.4, color=COL_05R, label="Concordant"),
        Line2D([0], [0], marker="s", linestyle="", markersize=4.2, color=COL_DISC, label="Discordant (Q2/Q4)"),
        Line2D([0], [0], color="#64748B", lw=0.85, ls="--", label="y = x"),
    ]
    fig.legend(handles=h_c, loc="lower left", bbox_to_anchor=(0.064, 0.018),
               ncol=3, fontsize=6.5, handlelength=1.2, handletextpad=0.35, columnspacing=1.15)
    fig.text(0.014, 0.418, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


# ---------------------------------------------------------------------------
# ROW 3 RIGHT: Panel d — Ultra-clean 2-color Nature cohort overview
# ---------------------------------------------------------------------------
def draw_panel_d_matrix(fig: plt.Figure, zf: zipfile.ZipFile):
    hist_df = load_csv(zf, "Fig01d_historical_dataset_roles")
    ext_df = load_csv(zf, "Fig01d_external_dataset_roles")

    rows = []
    for acc in HIST_ORDER:
        r = hist_df[hist_df["accession"] == acc].iloc[0]
        rows.append({
            "acc": acc, "name": COHORT_NAMES[acc], "col": COL_HIST,
            "is_ext": False,
            "sections": int(r["whole_sections"]),
            "patients": int(r["patient_or_proxies"]),
        })
    for acc in ["GSE268014", "GSE270678"]:
        r = ext_df[ext_df["accession"] == acc].iloc[0]
        rows.append({
            "acc": acc, "name": COHORT_NAMES[acc], "col": COL_05R,
            "is_ext": True,
            "sections": int(r["n_metadata_sections"]),
            "patients": int(r["n_metadata_patients"]),
        })
    df = pd.DataFrame(rows)

    # Spacious grouping with clear subheaders for Historical vs Frozen external
    y_pos = np.array([8.0, 7.1, 6.2, 5.3, 4.4, 3.5, 1.55, 0.65])

    ax = fig.add_axes([0.594, 0.068, 0.376, 0.320])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.68, 9.85)
    ax.axis("off")

    # Section subheaders (minimal typography, zero pill boxes, zero zebra stripes!)
    ax.text(0.5, 8.76, "Development cohorts  ·  124 sections", fontsize=6.45,
            fontweight="bold", color=COL_HIST, va="center", ha="left")
    ax.text(44.5, 9.35, "Sections", fontsize=6.55, fontweight="bold", color=COL_MUTED, va="center", ha="left")
    ax.text(74.5, 9.35, "Patients", fontsize=6.55, fontweight="bold", color=COL_MUTED, va="center", ha="left")
    ax.plot([0, 100], [9.02, 9.02], color="#CBD5E1", lw=0.7, zorder=2)

    ax.plot([0, 100], [2.78, 2.78], color="#CBD5E1", ls="--", lw=0.7, zorder=2)
    ax.text(0.5, 2.28, "External validation  ·  59 sections", fontsize=6.45,
            fontweight="bold", color=COL_05R, va="center", ha="left")

    sec_max = 43.0
    pat_max = 26.0
    sec_x0, sec_w = 44.5, 22.0
    pat_x0, pat_w = 74.5, 18.0

    for row, yv in zip(df.itertuples(), y_pos):
        ax.text(1.5, yv, row.name, ha="left", va="center",
                fontsize=7.0, color=COL_INK, fontweight="bold" if row.is_ext else "normal")

        # Track 1: Whole sections
        sw = row.sections / sec_max * sec_w
        ax.add_patch(Rectangle((sec_x0, yv - 0.21), sw, 0.42,
                               facecolor=row.col, alpha=0.92, edgecolor="none", zorder=3))
        ax.text(sec_x0 + sw + 1.3, yv, str(row.sections), ha="left", va="center",
                fontsize=6.7, color=COL_INK)

        # Track 2: Unique patients / proxies
        pw = row.patients / pat_max * pat_w
        ax.add_patch(Rectangle((pat_x0, yv - 0.21), pw, 0.42,
                               facecolor=row.col, alpha=0.52, edgecolor="none", zorder=3))
        ax.text(pat_x0 + pw + 1.3, yv, str(row.patients), ha="left", va="center",
                fontsize=6.7, color=COL_INK)

    # Bottom totals line
    ax.plot([0, 100], [0.0, 0.0], color="#222222", lw=0.7, zorder=2)
    ax.text(1.5, -0.38, "Total (8 cohorts)", ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=COL_INK)
    ax.text(sec_x0, -0.38, "183", ha="left", va="center",
            fontsize=6.75, fontweight="bold", color=COL_INK)
    ax.text(pat_x0, -0.38, "145*", ha="left", va="center",
            fontsize=6.75, fontweight="bold", color=COL_INK)

    fig.text(0.594, 0.415, "Spatial transcriptomics cohorts",
             fontsize=8.0, fontweight="bold", ha="left", va="bottom", color=COL_INK)
    fig.text(0.562, 0.418, "D", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FIG_ZIP) as zf:
        draw_panel_a_schematic(fig)
        draw_panel_b_he_and_mse(fig, zf)
        draw_panel_c_quadrants(fig, zf)
        draw_panel_d_matrix(fig, zf)

    stem = "Fig01_final"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=450)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", FIG_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
