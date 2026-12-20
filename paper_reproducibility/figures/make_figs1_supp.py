"""Nature Medicine-grade Supplementary Figure S1 (FigS1_final, 180 x 198 mm).

Distinct clinical-pathology visual suite (zero repeated chart types vs Figs 1-6):
- Panel A (Top Strip): 7-up official GEO H&E sub-pixel affine registration QC
- Panel B (Middle Left): Clinical Bland-Altman agreement plots (EMT & Peng-P,
  with Core Needle +/- 1.96 SD Limits of Agreement shaded bands)
- Panel C (Middle Right): Four-program polar concordance radar chart
  (Core needle n=8 filled polygon vs All 12 dashed polygon)
- Panel D (Bottom Full-Width): Paired Resection -> Biopsy slope ladders (EMT & Peng-P)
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
import numpy as np
import pandas as pd
from PIL import Image

FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
VB1_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VB1_VIRTUALBIOPSY_REVIEW.zip"
FEXT_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_EXTERNAL_VALIDATION_REVIEW.zip"
HE_DIR = Path(os.environ.get("VB_HE_DIR", "data/he_assets"))
OUT_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/supp_figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM, FIG_H_MM = 180.0, 198.0

COL_05R = "#0072B2"
COL_MAXCOV = "#009E73"
COL_SBS = "#E69F00"
COL_LOSS = "#D55E00"
COL_RAND = "#7C8794"
COL_INK = "#111111"
COL_MUTED = "#525C66"
COL_GRID = "#E6E9ED"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.4,
    "axes.titlesize": 6.85,
    "axes.labelsize": 6.05,
    "axes.labelcolor": COL_INK,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.62,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": COL_INK,
    "ytick.color": COL_INK,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 1.9,
    "ytick.major.size": 1.9,
    "legend.frameon": False,
    "text.color": COL_INK,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def affine_residual(x_mm, y_mm, px_x, px_y) -> float:
    X = np.c_[np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float), np.ones(len(x_mm))]
    cx, *_ = np.linalg.lstsq(X, px_x, rcond=None)
    cy, *_ = np.linalg.lstsq(X, px_y, rcond=None)
    return float(np.hypot(X @ cx - px_x, X @ cy - px_y).max())


def draw_panel_a_gallery(fig: plt.Figure, zf_fig: zipfile.ZipFile, zf_ext: zipfile.ZipFile):
    slides = [
        ("GSM8283897", "HNSCC · Fig 1,3,5", "fig", "source_data/Fig01c_example_mask.csv"),
        ("GSM8427428", "LUAD · Fig 2", "luad", None),
        ("GSM6433586", "TNBC · Fig 4", "fig", "source_data/Fig04b_adverse_example_mask.csv"),
        ("GSM8349861", "Gastric · Fig 5", "ext_npz", "input_geometry/GSM8349861.npz"),
        ("GSM8283904", "HNSCC · Fig 6", "fig", "source_data/Fig06a_1_software_output_mask.csv"),
        ("GSM8283918", "HNSCC · Fig 6", "fig", "source_data/Fig06a_2_software_output_mask.csv"),
        ("GSM8349891", "Gastric · Fig 6", "fig", "source_data/Fig06a_3_software_output_mask.csv"),
    ]
    w_t = 0.1255
    gap = 0.0110
    h_t = w_t * (FIG_W_MM / FIG_H_MM)  # exact square = 0.1141
    x_start = 0.022
    y_t = 0.788

    for k, (gsm, role, mode, rel) in enumerate(slides):
        img = np.asarray(Image.open(HE_DIR / f"{gsm}_hires.png").convert("RGB"), dtype=np.float32) / 255.0
        img_s = np.clip(0.84 * img + 0.16 * 1.0, 0.0, 1.0)
        sf = json.loads((HE_DIR / f"{gsm}_scalefactors.json").read_text(encoding="utf-8"))
        hs = float(sf["tissue_hires_scalef"])

        tp = pd.read_csv(HE_DIR / f"{gsm}_tissue_positions.csv",
                         header=None, names=["bc", "in_t", "ar", "ac", "pr", "pc"])
        if mode == "luad":
            lm = pd.read_csv(HE_DIR / f"{gsm}_luad_map.csv")
            mrg = lm.merge(tp, left_on=["array_row", "array_col"], right_on=["ar", "ac"], how="inner")
            px_x = mrg["pc"].to_numpy(dtype=float) * hs
            px_y = mrg["pr"].to_numpy(dtype=float) * hs
            resid = affine_residual(mrg["x_mm"], mrg["y_mm"], px_x, px_y)
            tx, ty = px_x, px_y
        elif mode == "ext_npz":
            z = np.load(io.BytesIO(zf_ext.read(rel)))
            ij = z["ij"]
            df_m = pd.DataFrame({"ar": ij[:, 0].astype(int), "ac": ij[:, 1].astype(int)})
            df_m["x_mm"] = df_m["ac"] * 0.05
            df_m["y_mm"] = df_m["ar"] * (0.05 * math.sqrt(3.0))
            mrg = df_m.merge(tp, on=["ar", "ac"], how="inner")
            px_x = mrg["pc"].to_numpy(dtype=float) * hs
            px_y = mrg["pr"].to_numpy(dtype=float) * hs
            resid = affine_residual(mrg["x_mm"], mrg["y_mm"], px_x, px_y)
            in_t = mrg["in_t"].to_numpy() == 1
            tx, ty = px_x[in_t], px_y[in_t]
        else:
            mk = pd.read_csv(io.BytesIO(zf_fig.read(rel)))
            mk["ac"] = np.rint(mk["x_mm"] / 0.05).astype(int)
            mk["ar"] = np.rint(mk["y_mm"] / (0.05 * math.sqrt(3.0))).astype(int)
            mrg = mk.merge(tp, on=["ar", "ac"], how="inner")
            px_x = mrg["pc"].to_numpy(dtype=float) * hs
            px_y = mrg["pr"].to_numpy(dtype=float) * hs
            resid = affine_residual(mrg["x_mm"], mrg["y_mm"], px_x, px_y)
            in_t = mrg["in_t"].to_numpy() == 1
            tx, ty = px_x[in_t], px_y[in_t]

        pad = 20.0
        lx0, lx1 = max(0.0, float(tx.min()) - pad), min(float(img.shape[1]), float(tx.max()) + pad)
        ly0, ly1 = max(0.0, float(ty.min()) - pad), min(float(img.shape[0]), float(ty.max()) + pad)
        span = max(lx1 - lx0, ly1 - ly0)
        mx, my = 0.5 * (lx0 + lx1), 0.5 * (ly0 + ly1)

        ax = fig.add_axes([x_start + k * (w_t + gap), y_t, w_t, h_t])
        ax.imshow(img_s, origin="upper")
        step = max(1, len(tx) // 300)
        ax.scatter(tx[::step], ty[::step], s=0.5, color=COL_05R, alpha=0.35, linewidths=0, rasterized=True)
        ax.set_xlim(mx - span / 2.0, mx + span / 2.0)
        ax.set_ylim(my + span / 2.0, my - span / 2.0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.55)

        cx_lbl = x_start + k * (w_t + gap) + w_t / 2.0
        fig.text(cx_lbl, y_t + h_t + 0.006, gsm, ha="center", va="bottom",
                 fontsize=4.95, fontweight="bold", color=COL_INK)
        rtxt = "< 0.001 px" if resid < 0.001 else f"{resid:.3f} px"
        fig.text(cx_lbl, y_t - 0.006, f"{role}\nmax err {rtxt}",
                 ha="center", va="top", fontsize=4.4, color=COL_MUTED, linespacing=1.18)

    fig.text(0.022, 0.934, "Sub-pixel H&E–Visium affine registration across all 7 showcase sections",
             fontsize=7.05, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.952, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_b_bland_altman(fig: plt.Figure, zf_vb1: zipfile.ZipFile):
    """Two stacked clinical Bland-Altman plots with Core Needle +/-1.96 SD LoA bands."""
    ip = pd.read_csv(io.BytesIO(zf_vb1.read("real_pairs/VB1_INOVA_PAIR_SCORES.csv")))
    sub = ip[ip["method"] == "VB1_LOG1P_FULL_LIBRARY"].copy()
    sub["mean_br"] = 0.5 * (sub["B"] + sub["R"])

    dev_styles = [
        ("Needle", "Core needle (8)", COL_05R, "o", 28),
        ("Forceps", "Forceps (2)", COL_MAXCOV, "s", 25),
        ("Fine needle aspiration", "FNA (1)", COL_LOSS, "D", 32),
        ("UNKNOWN", "Other (1)", COL_RAND, "^", 26),
    ]
    specs = [
        ("HALLMARK_EMT", "HALLMARK_EMT", 0.556, (0.37, 0.81), (-0.43, 0.25)),
        ("PENG_P", "Peng-P", 0.408, (0.65, 2.02), (-0.61, 0.36)),
    ]

    for k, (pkey, ptitle, y0, xlim, ylim) in enumerate(specs):
        df = sub[sub["program"] == pkey]
        ndl = df[df["biopsy_type"] == "Needle"]["B_minus_R"]
        mb, sd = float(ndl.mean()), float(ndl.std(ddof=1))
        lo, hi = mb - 1.96 * sd, mb + 1.96 * sd

        ax = fig.add_axes([0.072, y0, 0.506, 0.120])
        ax.axhspan(lo, hi, color=COL_05R, alpha=0.09, zorder=0)
        ax.axhline(0.0, color="#CBD5E1", lw=0.7, zorder=1)
        ax.axhline(mb, color=COL_05R, lw=1.0, ls="-", zorder=2)
        ax.axhline(lo, color=COL_05R, lw=0.8, ls="--", zorder=2)
        ax.axhline(hi, color=COL_05R, lw=0.8, ls="--", zorder=2)

        for dtype, dlbl, dcol, dmk, dsz in dev_styles:
            g = df[df["biopsy_type"] == dtype]
            if len(g):
                ax.scatter(g["mean_br"], g["B_minus_R"], s=dsz, color=dcol, marker=dmk,
                           edgecolor="white", lw=0.45, zorder=4)

        fna = df[df["biopsy_type"] == "Fine needle aspiration"].iloc[0]
        ax.annotate(f"FNA I509 ({float(fna['B_minus_R']):+.2f})",
                    xy=(float(fna["mean_br"]), float(fna["B_minus_R"])),
                    xytext=(float(fna["mean_br"]) + 0.08 * (xlim[1] - xlim[0]), float(fna["B_minus_R"]) + 0.04 * (ylim[1] - ylim[0])),
                    fontsize=4.75, fontweight="bold", color=COL_LOSS, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.14", color=COL_LOSS, lw=0.7))

        # Right-margin LoA annotations
        rx = xlim[1] + 0.012 * (xlim[1] - xlim[0])
        ax.text(rx, hi, f"+1.96 SD\n{hi:+.2f}", ha="left", va="center", fontsize=4.2, color=COL_05R, linespacing=1.0)
        ax.text(rx, lo, f"−1.96 SD\n{lo:+.2f}", ha="left", va="center", fontsize=4.2, color=COL_05R, linespacing=1.0)

        ax.text(0.018, 0.94, f"{ptitle}  ·  Needle bias {mb:+.3f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=5.1, fontweight="bold", color=COL_INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.84))
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_ylabel("B − R", fontsize=5.7, labelpad=1.8)
        if k == 1:
            ax.set_xlabel("Mean score  (Biopsy + Resection) / 2", fontsize=5.9, labelpad=1.8)

    leg_ax = fig.add_axes([0.068, 0.680, 0.510, 0.022])
    leg_ax.axis("off")
    leg_ax.legend(handles=[
        Line2D([0], [0], marker=dmk, ls="", ms=4.1, markerfacecolor=dcol,
               markeredgecolor="white", markeredgewidth=0.35, label=dlbl)
        for _, dlbl, dcol, dmk, _ in dev_styles
    ] + [Line2D([0], [0], color=COL_05R, ls="--", lw=0.8, label="Needle ±1.96 SD LoA")],
        loc="center left", ncol=5, fontsize=4.55, handletextpad=0.18, columnspacing=0.65, frameon=False)

    fig.text(0.022, 0.708, "Bland–Altman agreement in clinical LUAD pairs (GSE298714, n = 12)",
             fontsize=7.0, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.728, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_c_radar(fig: plt.Figure, zf_vb1: zipfile.ZipFile):
    """Four-program polar concordance radar chart (Core needle vs All 12)."""
    ag = pd.read_csv(io.BytesIO(zf_vb1.read("real_pairs/VB1_INOVA_AGREEMENT.csv")))
    sub = ag[ag["method"] == "VB1_LOG1P_FULL_LIBRARY"].copy()
    progs = [("PENG_P", "Peng-P"), ("STEINER_VI48", "VI48"), ("HALLMARK_EMT", "EMT"), ("HALLMARK_E2F", "E2F")]
    v_all = [float(sub[(sub["program"] == pk) & (sub["scope"] == "ALL")]["spearman"].iloc[0]) for pk, _ in progs]
    v_ndl = [float(sub[(sub["program"] == pk) & (sub["scope"] == "Needle")]["spearman"].iloc[0]) for pk, _ in progs]

    angles = np.linspace(0, 2 * np.pi, len(progs), endpoint=False)
    ang_c = np.concatenate([angles, [angles[0]]])
    va_c = np.concatenate([v_all, [v_all[0]]])
    vn_c = np.concatenate([v_ndl, [v_ndl[0]]])

    ax = fig.add_axes([0.678, 0.422, 0.278, 0.246], projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0.20, 1.12)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.4", "0.6", "0.8", "1.0"], fontsize=4.6, color=COL_MUTED)
    ax.set_rlabel_position(28)
    ax.set_xticks(angles)
    ax.set_xticklabels([pl for _, pl in progs], fontsize=5.9, fontweight="bold", color=COL_INK)
    ax.tick_params(axis="x", pad=4.0)
    ax.grid(color=COL_GRID, lw=0.6)
    ax.spines["polar"].set_color("#CBD5E1")
    ax.spines["polar"].set_linewidth(0.6)

    ax.plot(ang_c, va_c, color=COL_RAND, ls="--", lw=1.25, label="All (n=12)")
    ax.scatter(angles, v_all, s=18, facecolor="white", edgecolor=COL_RAND, lw=1.0, zorder=4)
    ax.fill(ang_c, vn_c, color=COL_05R, alpha=0.18, zorder=2)
    ax.plot(ang_c, vn_c, color=COL_05R, lw=1.85, label="Core needle (n=8)", zorder=3)
    ax.scatter(angles, v_ndl, s=24, color=COL_05R, edgecolor="white", lw=0.45, zorder=5)

    # Direct rho labels near core-needle vertices
    for ang, vn, va in zip(angles, v_ndl, v_all):
        ax.text(ang, vn + 0.095, f"{vn:.2f}", ha="center", va="center",
                fontsize=4.9, fontweight="bold", color=COL_05R)

    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=4.95,
              handlelength=1.25, columnspacing=0.9, frameon=False)
    fig.text(0.676, 0.708, "Concordance radar (Spearman ρ)", fontsize=7.0, ha="left", va="bottom", color=COL_INK)
    fig.text(0.642, 0.728, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_d_ladders(fig: plt.Figure, zf_vb1: zipfile.ZipFile):
    """Side-by-side paired Resection -> Biopsy slope ladders (EMT & Peng-P)."""
    ip = pd.read_csv(io.BytesIO(zf_vb1.read("real_pairs/VB1_INOVA_PAIR_SCORES.csv")))
    sub = ip[ip["method"] == "VB1_LOG1P_FULL_LIBRARY"].copy()
    col_map = {"Needle": COL_05R, "Forceps": COL_MAXCOV, "Fine needle aspiration": COL_LOSS, "UNKNOWN": COL_RAND}

    specs = [
        ("HALLMARK_EMT", "HALLMARK_EMT", 0.088, (0.31, 0.84)),
        ("PENG_P", "Peng-P", 0.564, (0.56, 2.04)),
    ]
    for k, (pkey, ptitle, x0, ylim) in enumerate(specs):
        df = sub[sub["program"] == pkey]
        ax = fig.add_axes([x0, 0.068, 0.388, 0.214])
        ax.grid(axis="y", color=COL_GRID, lw=0.45, zorder=0)

        for _, r in df.iterrows():
            dt = str(r["biopsy_type"])
            c = col_map[dt]
            is_fna = (dt == "Fine needle aspiration")
            lw = 2.0 if is_fna else 0.95
            al = 0.95 if is_fna else 0.62
            ax.plot([0.0, 1.0], [float(r["R"]), float(r["B"])], color=c, lw=lw, alpha=al,
                    zorder=5 if is_fna else 2)
            ax.scatter([0.0, 1.0], [float(r["R"]), float(r["B"])],
                       s=28 if is_fna else 16, marker="D" if is_fna else "o",
                       color=c, edgecolor="white", lw=0.35, zorder=6 if is_fna else 3)
            if is_fna:
                ax.text(1.03, float(r["B"]), f"FNA I509\n({float(r['B_minus_R']):+.2f})",
                        ha="left", va="center", fontsize=4.65, fontweight="bold", color=COL_LOSS, linespacing=1.08)

        ax.set_xlim(-0.14, 1.32)
        ax.set_ylim(*ylim)
        ax.set_xticks([0.0, 1.0])
        ax.set_xticklabels(["Surgical resection (R)", "Clinical biopsy (B)"], fontsize=5.8, fontweight="bold")
        ax.set_title(ptitle, fontsize=6.4, fontweight="bold", pad=3.2)
        if k == 0:
            ax.set_ylabel("Program score (log1p)", fontsize=5.95, labelpad=2.0)

    fig.text(0.022, 0.312, "Paired patient resection-to-biopsy slope ladders (GSE298714, LUAD, n = 12)",
             fontsize=7.0, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.332, "D", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FIG_ZIP) as zf_fig, zipfile.ZipFile(FEXT_ZIP) as zf_ext, zipfile.ZipFile(VB1_ZIP) as zf_vb1:
        draw_panel_a_gallery(fig, zf_fig, zf_ext)
        draw_panel_b_bland_altman(fig, zf_vb1)
        draw_panel_c_radar(fig, zf_vb1)
        draw_panel_d_ladders(fig, zf_vb1)

    stem = "FigS1_final"
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", OUT_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
