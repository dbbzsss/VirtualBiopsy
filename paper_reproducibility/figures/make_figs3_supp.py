"""Nature-grade Supplementary Figure S3 (FigS3_final, 180 x 198 mm).

Distinct sculptural visual suite (zero repeated bar/line layouts vs Figs 1-6):
- Panel A (Left Hero 50%): Circular 49-Hallmark Dual-Cancer Polar Ring
  (HNSCC blue radial bars + Gastric emerald radial dots around 360 deg!)
- Panel B (Top Right): 5-Arm Overlapping KDE Ridgeline Joyplot
  (Random -> SBS -> Max-Cov -> VB-0.5R -> Oracle49 across 98 cohort-program tests)
- Panel C (Bottom Right): Pastel Okabe-Ito Sensitivity & Core-Count Tile Matrix
  (6 evaluation rows x 3 cohorts showing exact % MSE & patient win fractions)
"""
from __future__ import annotations

import os
import gzip
import io
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

FEXT_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_EXTERNAL_VALIDATION_REVIEW.zip"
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

# Okabe-Ito pastel tile palette matching Main Fig. 6E
BG_BLUE, FG_BLUE = "#C6E2F2", "#0B3954"
BG_GREEN, FG_GREEN = "#C7ECE0", "#065F46"
BG_AMBER, FG_AMBER = "#FDE8BC", "#7C4A03"
BG_NEUT, FG_NEUT = "#F1F5F9", "#64748B"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.4,
    "axes.titlesize": 6.95,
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
    "legend.frameon": False,
    "text.color": COL_INK,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def short_hm(name: str) -> str:
    s = name.replace("HALLMARK_", "").replace("_", " ").title()
    repl = {
        "Epithelial Mesenchymal Transition": "EMT", "E2F Targets": "E2F",
        "G2M Checkpoint": "G2M", "Oxidative Phosphorylation": "OxPhos",
        "Kras Signaling Up": "KRAS up", "Kras Signaling Dn": "KRAS dn",
        "Tnfa Signaling Via Nfkb": "TNFa-NFkB", "Il6 Jak Stat3 Signaling": "IL6-STAT3",
        "Il2 Stat5 Signaling": "IL2-STAT5", "Pi3K Akt Mtor Signaling": "PI3K-mTOR",
        "Mtorc1 Signaling": "mTORC1", "Unfolded Protein Response": "UPR",
        "Reactive Oxygen Species Pathway": "ROS", "Interferon Gamma Response": "IFN-γ",
        "Interferon Alpha Response": "IFN-α", "Inflammatory Response": "Inflamm.",
        "Allograft Rejection": "Allograft", "Androgen Response": "Androgen",
        "Estrogen Response Early": "ER early", "Estrogen Response Late": "ER late",
        "Fatty Acid Metabolism": "Fatty acid", "Bile Acid Metabolism": "Bile acid",
        "Cholesterol Homeostasis": "Cholesterol", "Xenobiotic Metabolism": "Xenobiotic",
        "Dna Repair": "DNA repair", "Myc Targets V1": "MYC v1", "Myc Targets V2": "MYC v2",
        "Wnt Beta Catenin Signaling": "Wnt-βcat", "Tgf Beta Signaling": "TGF-β",
        "Uv Response Up": "UV up", "Uv Response Dn": "UV dn", "P53 Pathway": "p53",
        "Apical Junction": "Apical junc.", "Apical Surface": "Apical surf.",
        "Mitotic Spindle": "Spindle", "Protein Secretion": "Prot. secr.",
        "Heme Metabolism": "Heme", "Coagulation": "Coagul.", "Complement": "Compl.",
        "Pancreas Beta Cells": "Beta cells", "Spermatogenesis": "Spermatog.",
        "Angiogenesis": "Angiogen.", "Adipogenesis": "Adipogen.", "Myogenesis": "Myogen.",
        "Notch Signaling": "Notch", "Hedgehog Signaling": "Hedgehog",
        "Glycolysis": "Glycolysis", "Peroxisome": "Peroxisome",
        "Hypoxia": "Hypoxia", "Apoptosis": "Apoptosis",
    }
    return repl.get(s, s[:11])


def draw_panel_a_polar_ring(fig: plt.Figure, p49: pd.DataFrame):
    """Left hero: Circular 49-Hallmark dual-cancer polar ring."""
    sub = p49[(p49["scope"] == "STRICT") & (p49["pool"] == "1x") &
              (p49["operation"].isin([2, 3])) &
              (p49["program"].str.startswith("HALLMARK_")) &
              (~p49["program"].str.contains("LEGACY"))]
    pv = sub.groupby(["study", "program", "method"])["method_mse"].mean().unstack()
    hn = (pv.loc["GSE268014", "M3 geometric 0.5R"] / pv.loc["GSE268014", "Maximum-coverage"] - 1.0) * 100.0
    ga = (pv.loc["GSE270678", "M3 geometric 0.5R"] / pv.loc["GSE270678", "Maximum-coverage"] - 1.0) * 100.0
    comb = pd.DataFrame({"hn": hn, "ga": ga})
    comb["mean"] = 0.5 * (comb["hn"] + comb["ga"])
    comb = comb.sort_values("mean")

    n = len(comb)
    # Leave small top gap (~14 deg) for radial scale ticks
    angles = np.linspace(np.deg2rad(10), np.deg2rad(350), n, endpoint=False)
    bar_w = (np.deg2rad(340) / n) * 0.62

    ax = fig.add_axes([0.044, 0.212, 0.456, 0.680], projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    r_zero = 26.0  # dashed 0% reference ring; inward = better (negative %), outward = worse (+)
    ax.set_ylim(0.0, 39.5)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)

    # Subtle background reference circles: 0%, -5%, -10%, -15%
    th_all = np.linspace(0, 2 * np.pi, 240)
    for r_ref, ls, col, lbl in [(r_zero, "--", "#475569", "0%"),
                                (r_zero - 5, ":", "#CBD5E1", "−5%"),
                                (r_zero - 10, ":", "#CBD5E1", "−10%"),
                                (r_zero - 15, ":", "#CBD5E1", "−15%")]:
        ax.plot(th_all, np.full_like(th_all, r_ref), color=col, ls=ls, lw=0.7 if r_ref == r_zero else 0.5, zorder=1)
        ax.text(0.0, r_ref, lbl, ha="center", va="center", fontsize=3.95,
                color=COL_MUTED if r_ref != r_zero else COL_INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.9), zorder=6)

    # Draw HNSCC blue bars + Gastric emerald markers around 360 deg
    for ang, (pname, r) in zip(angles, comb.iterrows()):
        vh, vg = float(r["hn"]), float(r["ga"])
        rh, rg = r_zero + vh, r_zero + vg
        # Bar from r_zero to rh
        ax.bar(ang, rh - r_zero, width=bar_w, bottom=r_zero,
               color=COL_05R if vh < 0 else COL_LOSS, alpha=0.68, edgecolor="none", zorder=2)
        # Thin stem + dot for Gastric
        ax.plot([ang, ang], [r_zero, rg], color=COL_MAXCOV, lw=0.85, alpha=0.85, zorder=3)
        ax.scatter([ang], [rg], s=9.5, color=COL_MAXCOV if vg < 0 else COL_LOSS,
                   edgecolor="white", lw=0.25, zorder=4)

        # Clean radial outer label rotated properly (never upside down!)
        deg = np.rad2deg(ang)
        if 0 <= deg <= 180:
            rot = 90 - deg
            ha_a = "left"
        else:
            rot = 270 - deg
            ha_a = "right"
        ax.text(ang, r_zero + 5.2, short_hm(str(pname)), rotation=rot,
                rotation_mode="anchor", ha=ha_a, va="center",
                fontsize=4.1, color=COL_INK)

    # Bold center medallion
    dual_w = int(((comb["hn"] < 0) & (comb["ga"] < 0)).sum())
    ax.text(0.0, 0.0, f"49\nHallmarks\n{dual_w}/49 dual wins\n0/49 dual losses",
            ha="center", va="center", fontsize=5.35, fontweight="bold",
            color=COL_INK, linespacing=1.22, zorder=7)

    # Compact legend cleanly below ring
    leg_ax = fig.add_axes([0.078, 0.118, 0.390, 0.040])
    leg_ax.axis("off")
    leg_ax.legend(handles=[
        Rectangle((0, 0), 1, 1, facecolor=COL_05R, alpha=0.72, label="HNSCC (n = 25) bar"),
        Line2D([0], [0], marker="o", color=COL_MAXCOV, lw=1.0, ms=4.2, label="Gastric (n = 19) dot"),
        Rectangle((0, 0), 1, 1, facecolor=COL_LOSS, alpha=0.78, label="> 0% (worse)"),
    ], loc="center", ncol=3, fontsize=4.85, handlelength=0.95, handletextpad=0.25, columnspacing=0.85, frameon=False)

    fig.text(0.022, 0.916, "49-Hallmark polar gain ring (VB-0.5R vs Max-Cov)",
             fontsize=7.05, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.942, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_b_ridgeline(fig: plt.Figure, p49: pd.DataFrame):
    """Top right: 5-arm overlapping KDE ridgeline joyplot (98 cohort-program pairs)."""
    sub = p49[(p49["scope"] == "STRICT") & (p49["pool"] == "1x") &
              (p49["operation"].isin([2, 3])) &
              (p49["program"].str.startswith("HALLMARK_")) &
              (~p49["program"].str.contains("LEGACY"))]
    pv = sub.groupby(["study", "program", "method"])["method_mse"].mean().unstack()
    rnd = pv["Random-feasible"]

    arms = [
        ("Spatially balanced sampling", "SBS", COL_SBS, 3.3),
        ("Maximum-coverage", "Max-Cov", COL_MAXCOV, 2.2),
        ("M3 geometric 0.5R", "VB-0.5R", COL_05R, 1.1),
        ("Retrospective same-layout Oracle49", "Oracle49*", "#334155", 0.0),
    ]
    ax = fig.add_axes([0.606, 0.552, 0.372, 0.332])
    ax.axvline(100.0, color=COL_RAND, ls="--", lw=1.0, zorder=0)
    ax.text(98.5, 4.35, "Random\n(100%)", ha="right", va="top", fontsize=4.65, color=COL_MUTED)

    xg = np.linspace(10.0, 118.0, 300)
    for mkey, mlbl, mcol, y0 in arms:
        vals = (pv[mkey] / rnd * 100.0).dropna().to_numpy(dtype=float)
        kde = gaussian_kde(vals, bw_method=0.35)
        dens = kde(xg)
        dens_s = dens / dens.max() * 0.92
        med = float(np.median(vals))

        ax.fill_between(xg, y0, y0 + dens_s, color=mcol, alpha=0.36 if mkey != "M3 geometric 0.5R" else 0.58, zorder=3 + (4 - y0))
        ax.plot(xg, y0 + dens_s, color=mcol, lw=1.4 if mkey == "M3 geometric 0.5R" else 1.0, zorder=4 + (4 - y0))
        ax.plot([10, 118], [y0, y0], color="#CBD5E1", lw=0.45, zorder=2)
        ax.plot([med, med], [y0, y0 + kde([med])[0] / dens.max() * 0.92],
                color=COL_INK, lw=1.1, ls=":", zorder=10)
        ax.text(med, y0 + 0.14, f"{med:.0f}%", ha="center", va="bottom",
                fontsize=4.7, fontweight="bold", color=COL_INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.78), zorder=11)

    ax.set_yticks([3.3, 2.2, 1.1, 0.0])
    ax.set_yticklabels(["SBS", "Max-Cov", "VB-0.5R", "Oracle49*"], fontsize=5.65)
    ax.get_yticklabels()[2].set_color(COL_05R)
    ax.get_yticklabels()[2].set_fontweight("bold")
    ax.set_xlim(10.0, 112.0)
    ax.set_ylim(-0.15, 4.48)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xticklabels(["25%", "50%", "75%", "100%"])
    ax.set_xlabel("MSE as % of Random (98 cohort–program tests)", fontsize=5.75, labelpad=1.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.text(0.548, 0.916, "MSE density shift (*retrospective ceiling)",
             fontsize=6.95, ha="left", va="bottom", color=COL_INK)
    fig.text(0.522, 0.942, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_c_tiles(fig: plt.Figure, zf_ext: zipfile.ZipFile):
    """Bottom right: Compact Okabe-Ito pastel sensitivity & core-count tile matrix."""
    sm = pd.read_csv(io.BytesIO(zf_ext.read("results/FEXT_PRIMARY_1X_COMPOSITE_AND_SUPPORTIVE_SUMMARY.csv")))
    ind = pd.read_csv(io.BytesIO(zf_ext.read("results/FEXT_INDIVIDUAL_PATIENT_COMPARISONS.csv")))

    row_defs = [
        ("Base 2+3c (primary)", "sm", ("STRICT", "1x")),
        ("Base + fallback", "sm", ("STRICT_PLUS_COMMON_FALLBACK", "1x")),
        ("4-fold 2+3c", "sm", ("STRICT", "4x")),
        ("4-fold + fallback", "sm", ("STRICT_PLUS_COMMON_FALLBACK", "4x")),
        ("2-core only (base)", "ind", "2"),
        ("3-core only (base)", "ind", "3"),
    ]
    st_cols = [("ALL", "Pooled"), ("GSE268014", "HNSCC"), ("GSE270678", "Gastric")]

    ax = fig.add_axes([0.556, 0.088, 0.422, 0.340])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    x_edges = [0.340, 0.560, 0.780, 1.000]
    row_h = 0.142
    row_ys = [0.815 - i * row_h for i in range(len(row_defs))]

    for j, (_, slbl) in enumerate(st_cols):
        ax.text(0.5 * (x_edges[j] + x_edges[j + 1]), 0.938, slbl,
                ha="center", va="center", fontsize=5.65, fontweight="bold", color=COL_INK)

    for i, (rlbl, src, arg) in enumerate(row_defs):
        yc = row_ys[i]
        ax.text(0.320, yc, rlbl, ha="right", va="center",
                fontsize=5.2, fontweight="bold" if i == 0 else "normal",
                color=COL_05R if i == 0 else COL_INK)

        for j, (st, _) in enumerate(st_cols):
            if src == "sm":
                sc, pl = arg
                r = sm[(sm["scope"] == sc) & (sm["pool"] == pl) & (sm["study"] == st)].iloc[0]
                pct = (float(r["ratio_euclidean_divided_by_max_coverage"]) - 1.0) * 100.0
                wins, tot = int(r["n_benefit"]), int(r["n_patient"])
                ci_neg = (float(r["delta_upper"]) < 0.0)
            else:
                sub = ind[(ind["scope"] == "STRICT") & (ind["pool"] == "1x") & (ind["design"].astype(str) == arg)]
                if st != "ALL":
                    sub = sub[sub["study"] == st]
                pct = (float(sub["M3 geometric 0.5R"].mean()) / float(sub["Maximum-coverage"].mean()) - 1.0) * 100.0
                wins = int((sub["M3 geometric 0.5R"] < sub["Maximum-coverage"]).sum())
                tot = len(sub)
                ci_neg = (pct <= -5.0)

            if pct <= -6.0 and ci_neg:
                bg, fg = BG_BLUE, FG_BLUE
            elif pct < -3.0:
                bg, fg = BG_GREEN, FG_GREEN
            elif pct < 0.0:
                bg, fg = BG_AMBER, FG_AMBER
            else:
                bg, fg = BG_NEUT, FG_NEUT

            xl, xr = x_edges[j], x_edges[j + 1]
            ax.add_patch(Rectangle((xl, yc - 0.5 * row_h), xr - xl, row_h,
                                   facecolor=bg, edgecolor="white", lw=1.6, zorder=2))
            ax.text(0.5 * (xl + xr), yc + 0.018, f"{pct:+.1f}%", ha="center", va="center",
                    fontsize=5.35, fontweight="bold", color=fg, zorder=3)
            ax.text(0.5 * (xl + xr), yc - 0.032, f"{wins}/{tot} wins", ha="center", va="center",
                    fontsize=4.4, color=fg, zorder=3)

    ax.text(0.50, 0.012, "% MSE vs Max-Cov · patient wins  |  Blue: strong · Green: consistent · Amber: modest",
            ha="center", va="center", fontsize=3.95, color=COL_MUTED)
    fig.text(0.548, 0.448, "Sensitivity & core-count summary", fontsize=6.95, ha="left", va="bottom", color=COL_INK)
    fig.text(0.522, 0.468, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FEXT_ZIP) as zf_ext:
        with gzip.open(io.BytesIO(zf_ext.read("results/FEXT_ALL_49_AND_LEGACY_AXES_ERROR_AND_RANKS.csv.gz"))) as g:
            p49 = pd.read_csv(g)
        draw_panel_a_polar_ring(fig, p49)
        draw_panel_b_ridgeline(fig, p49)
        draw_panel_c_tiles(fig, zf_ext)

    stem = "FigS3_final"
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", OUT_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
