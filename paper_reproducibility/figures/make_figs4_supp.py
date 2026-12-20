"""Nature / Cell-grade Supplementary Figure S4 (FigS4_final, 180 x 192 mm).

Distinct genomics-style visual suite (zero repeated layouts vs Figs 1-6 & S1-S3):
- Panel A (Top Full-Width): 59-Section OncoPrint Multi-Track Barcode sorted by
  tissue area (Cohort strip, Area heat strip, Edge heat strip, 1-core search rescue
  track, 3-core yield vs physical ceiling track, pinning landmarks 1, 2, 3).
- Panel B (Bottom Left): 2D Joint Gaussian KDE Contours (HNSCC vs Gastric) with
  synchronized top + right 1D marginal density curves.
- Panel C (Bottom Right): Measured 2-thread CPU runtime phase breakdown bars
  (seconds & %) + sleek resource & assay-completeness summary strip.
"""
from __future__ import annotations

import os
import io
import math
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

FIG_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_MAIN_FIGURES_REVIEW.zip"
FEXT_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_EXTERNAL_VALIDATION_REVIEW.zip"
OUT_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/supp_figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM, FIG_H_MM = 180.0, 192.0
SPOT_AREA_MM2 = 0.5 * math.sqrt(3.0) * 0.1 * 0.1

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


def draw_panel_a_oncoprint(fig: plt.Figure, zf_fig: zipfile.ZipFile, zf_ext: zipfile.ZipFile):
    """59-section OncoPrint multi-track barcode sorted by descending tissue area."""
    cen = pd.read_csv(io.BytesIO(zf_fig.read("source_data/Fig06a_morphology_selection_census.csv")))
    cen["area_mm2"] = cen["area"] * SPOT_AREA_MM2
    cen["edge_pct"] = cen["edge"] * 100.0
    cen["cohort"] = np.where(cen["sid"].str.startswith("GSM8283"), "HNSCC", "Gastric")

    resc = pd.read_csv(io.BytesIO(zf_ext.read("results/FEXT_4X_RESCUED_SUPPORT_WITHOUT_CHANGING_ANCHORS.csv")))
    resc["base_pct"] = resc["oneX_strict"] / 128.0 * 100.0
    resc["fourx_pct"] = resc["fourX_strict"] / 128.0 * 100.0
    resc["phys_pct"] = (128.0 - resc["physically_impossible_original_anchor"]) / 128.0 * 100.0

    r1 = resc[resc["operation"] == 1][["section", "base_pct", "fourx_pct", "phys_pct"]].rename(
        columns={"section": "sid", "base_pct": "b1", "fourx_pct": "f1", "phys_pct": "p1"})
    r3 = resc[resc["operation"] == 3][["section", "base_pct", "fourx_pct", "phys_pct"]].rename(
        columns={"section": "sid", "base_pct": "b3", "fourx_pct": "f3", "phys_pct": "p3"})

    m = cen.merge(r1, on="sid").merge(r3, on="sid").sort_values("area_mm2", ascending=False).reset_index(drop=True)
    n = len(m)
    xs = np.arange(n)

    x_ax, w_ax = 0.098, 0.878
    # Index where Area drops below 15 mm^2
    split_i = int((m["area_mm2"] >= 15.0).sum()) - 0.5

    landmarks = {"GSM8283904": ("1", COL_MAXCOV), "GSM8283918": ("2", COL_SBS), "GSM8349891": ("3", COL_LOSS)}

    # --- Track 5 (top): 3-core yield + physical wall cap ---
    ax_3 = fig.add_axes([x_ax, 0.548, w_ax, 0.132])
    ax_3.bar(xs, m["f3"], width=0.80, color="#56B4E9", zorder=2, label="4-fold gain")
    ax_3.bar(xs, m["b3"], width=0.80, color=COL_05R, zorder=3, label="Base yield")
    ax_3.scatter(xs, m["p3"], s=6.5, marker="_", color=COL_INK, lw=1.0, zorder=4, label="Phys. ceiling")
    ax_3.axvline(split_i, color=COL_LOSS, ls="--", lw=0.95, zorder=5)
    ax_3.text(split_i - 0.6, 68.0, "Area ≥ 15 mm²  ←", ha="right", va="top",
              fontsize=4.7, fontweight="bold", color=COL_LOSS)
    ax_3.text(split_i + 0.6, 68.0, "→  < 15 mm²", ha="left", va="top",
              fontsize=4.7, fontweight="bold", color=COL_LOSS)
    ax_3.set_xlim(-0.7, n - 0.3)
    ax_3.set_ylim(0, 72)
    ax_3.set_yticks([0, 30, 60])
    ax_3.set_yticklabels(["0%", "30%", "60%"], fontsize=5.1)
    ax_3.set_xticks([0, 14, 29, 44, 58])
    ax_3.set_xticklabels(["1", "15", "30", "45", "59"], fontsize=5.2)
    ax_3.set_xlabel("External sections sorted by tissue area (largest → smallest, n = 59)", fontsize=5.75, labelpad=1.8)
    ax_3.set_ylabel("3-core\nyield", fontsize=5.35, labelpad=4.0)

    # --- Track 4: 1-core search rescue (Base + sky-blue 4-fold rescue!) ---
    ax_1 = fig.add_axes([x_ax, 0.696, w_ax, 0.132])
    ax_1.bar(xs, m["f1"], width=0.80, color="#56B4E9", zorder=2, label="4-fold rescue")
    ax_1.bar(xs, m["b1"], width=0.80, color=COL_05R, zorder=3, label="Base yield")
    ax_1.scatter(xs, m["p1"], s=6.5, marker="_", color=COL_INK, lw=1.0, zorder=4, label="Phys. ceiling")
    ax_1.axvline(split_i, color=COL_LOSS, ls="--", lw=0.95, zorder=5)
    ax_1.set_xlim(-0.7, n - 0.3)
    ax_1.set_ylim(0, 98)
    ax_1.set_yticks([0, 45, 90])
    ax_1.set_yticklabels(["0%", "45%", "90%"], fontsize=5.1)
    ax_1.set_xticks([])
    ax_1.set_ylabel("1-core\nyield", fontsize=5.35, labelpad=4.0)
    ax_1.legend(loc="upper right", ncol=3, fontsize=4.65, handlelength=0.9,
                handletextpad=0.25, columnspacing=0.65, frameon=False)

    # --- Tracks 1-3 (thin OncoPrint metadata strips) ---
    strip_specs = [
        (0.842, "Edge\n(%)", m["edge_pct"].to_numpy(), mpl.colormaps["YlOrBr"], 12.0, 78.0),
        (0.866, "Area\n(mm²)", m["area_mm2"].to_numpy(), mpl.colormaps["YlGnBu"], 4.0, 44.0),
    ]
    for y_s, ylbl, vals, cmap, vmin, vmax in strip_specs:
        ax_s = fig.add_axes([x_ax, y_s, w_ax, 0.018])
        ax_s.imshow(vals[None, :], aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax_s.axvline(split_i, color=COL_LOSS, ls="--", lw=0.85)
        ax_s.set_yticks([0])
        ax_s.set_yticklabels([ylbl], fontsize=4.65, linespacing=0.95)
        ax_s.set_xticks([])
        for sp in ax_s.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("white")
            sp.set_linewidth(0.4)

    # Cohort strip at top
    ax_c = fig.add_axes([x_ax, 0.890, w_ax, 0.018])
    coh_rgb = np.array([[0, 114, 178] if c == "HNSCC" else [0, 158, 115] for c in m["cohort"]], dtype=float)[None, :, :] / 255.0
    ax_c.imshow(coh_rgb, aspect="auto", interpolation="nearest")
    ax_c.axvline(split_i, color=COL_LOSS, ls="--", lw=0.85)
    ax_c.set_yticks([0])
    ax_c.set_yticklabels(["Cohort"], fontsize=4.65)
    ax_c.set_xticks([])
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("white")
        sp.set_linewidth(0.4)

    # Pin landmarks 1, 2, 3 directly above the Cohort barcode strip!
    for sid, (bnum, bcol) in landmarks.items():
        idx = int(m.index[m["sid"] == sid][0])
        fx = x_ax + ((idx + 0.5) / n) * w_ax
        fig.text(fx, 0.916, bnum, ha="center", va="center", fontsize=4.65, fontweight="bold", color="white",
                 bbox=dict(boxstyle="circle,pad=0.22", facecolor=bcol, edgecolor="white", lw=0.6))

    # Mini cohort legend top-right above barcode
    leg_ax = fig.add_axes([0.742, 0.916, 0.236, 0.024])
    leg_ax.axis("off")
    leg_ax.legend(handles=[
        Rectangle((0, 0), 1, 1, facecolor=COL_05R, label="HNSCC (26)"),
        Rectangle((0, 0), 1, 1, facecolor=COL_MAXCOV, label="Gastric (33)"),
    ], loc="center right", ncol=2, fontsize=4.85, handlelength=0.85, columnspacing=0.8, frameon=False)

    fig.text(0.098, 0.930, "59-section OncoPrint barcode: morphology, 1-core search rescue & 3-core physical wall",
             fontsize=6.95, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.950, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_b_joint_kde(fig: plt.Figure, zf_fig: zipfile.ZipFile):
    """Bottom left: 2D joint KDE contours (HNSCC vs Gastric) + top/right marginal KDEs."""
    cen = pd.read_csv(io.BytesIO(zf_fig.read("source_data/Fig06a_morphology_selection_census.csv")))
    cen["area_mm2"] = cen["area"] * SPOT_AREA_MM2
    cen["edge_pct"] = cen["edge"] * 100.0
    cen["cohort"] = np.where(cen["sid"].str.startswith("GSM8283"), "HNSCC", "Gastric")

    xlim, ylim = (0.0, 48.0), (10.0, 82.0)
    ax_m = fig.add_axes([0.072, 0.076, 0.344, 0.266])
    ax_t = fig.add_axes([0.072, 0.348, 0.344, 0.068], sharex=ax_m)
    ax_r = fig.add_axes([0.422, 0.076, 0.072, 0.266], sharey=ax_m)

    ax_m.axvline(15.0, color=COL_LOSS, ls=":", lw=0.9, zorder=1)
    ax_m.axhline(40.0, color=COL_LOSS, ls=":", lw=0.9, zorder=1)
    ax_m.add_patch(Rectangle((15.0, ylim[0]), xlim[1] - 15.0, 40.0 - ylim[0],
                             facecolor=COL_MAXCOV, alpha=0.055, edgecolor="none", zorder=0))

    gx, gy = np.meshgrid(np.linspace(*xlim, 100), np.linspace(*ylim, 100))
    tx = np.linspace(*xlim, 160)
    ty = np.linspace(*ylim, 160)

    for st, col, mk, lbl in [("HNSCC", COL_05R, "o", "HNSCC (26)"),
                             ("Gastric", COL_MAXCOV, "^", "Gastric (33)")]:
        sub = cen[cen["cohort"] == st]
        x, y = sub["area_mm2"].to_numpy(), sub["edge_pct"].to_numpy()
        k2 = gaussian_kde(np.vstack([x, y]), bw_method=0.65)
        Z = k2(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        levels = np.quantile(Z[Z > Z.max() * 0.12], [0.25, 0.55, 0.85])
        ax_m.contour(gx, gy, Z, levels=levels, colors=[col], linewidths=[0.65, 0.9, 1.2], alpha=0.80, zorder=2)
        ax_m.scatter(x, y, s=16, color=col, marker=mk, edgecolor="white", lw=0.3, alpha=0.85, label=lbl, zorder=4)

        kx = gaussian_kde(x, bw_method=0.55)
        ax_t.fill_between(tx, 0, kx(tx), color=col, alpha=0.28)
        ax_t.plot(tx, kx(tx), color=col, lw=1.05)

        ky = gaussian_kde(y, bw_method=0.55)
        ax_r.fill_betweenx(ty, 0, ky(ty), color=col, alpha=0.28)
        ax_r.plot(ky(ty), ty, color=col, lw=1.05)

    ax_m.text(46.8, 38.2, "Empirical high-yield region\n(33/59 sections)", ha="right", va="top",
              fontsize=5.0, fontweight="bold", color="#065F46", linespacing=1.12,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.5, alpha=0.82))
    ax_m.set_xlim(*xlim)
    ax_m.set_ylim(*ylim)
    ax_m.set_xticks([0, 15, 30, 45])
    ax_m.set_yticks([20, 40, 60, 80])
    ax_m.set_yticklabels(["20%", "40%", "60%", "80%"])
    ax_m.set_xlabel("Tissue capture area (mm²)", fontsize=5.95, labelpad=2.0)
    ax_m.set_ylabel("Edge-spot fraction (%)", fontsize=5.95, labelpad=1.8)
    ax_m.legend(loc="upper right", fontsize=4.8, handletextpad=0.2, frameon=True,
                facecolor="white", edgecolor="none", framealpha=0.86)

    for ax_s in (ax_t, ax_r):
        ax_s.axis("off")

    fig.text(0.072, 0.428, "Joint morphology density (HNSCC vs Gastric)", fontsize=6.95, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.452, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_c_resources(fig: plt.Figure, zf_ext: zipfile.ZipFile):
    """Bottom right: Stacked CPU wall-time phase bars + sleek summary table strip."""
    rt = pd.read_csv(io.BytesIO(zf_ext.read("results/FEXT_GEOMETRY_MEASURED_RUNTIME_PHASES.csv"))).set_index("study")
    sup = pd.read_csv(io.BytesIO(zf_ext.read("results/FEXT_ASSAY_AND_PROGRAM_SUPPORT.csv")))

    ax = fig.add_axes([0.594, 0.242, 0.382, 0.146])
    phases = [
        ("mmd", "VB-0.5R kernel", COL_05R),
        ("coords", "Coordinates", "#56B4E9"),
        ("base", "Baselines", "#94A3B8"),
        ("sel", "Selection", "#CBD5E1"),
    ]
    studies = [("GSE270678", "Gastric\n(33 sec)"), ("GSE268014", "HNSCC\n(26 sec)")]
    ys = np.array([0.0, 1.0])

    for yi, (st, slbl) in zip(ys, studies):
        r = rt.loc[st]
        n = float(r["geometry_sections"])
        vals = {
            "mmd": float(r["mmd_kernel_s"]) / n,
            "coords": (float(r["coordinates_generation_legacy_s"]) + float(r["coordinates_generation_expanded_s"])) / n,
            "base": float(r["geometry_baseline_objectives_s"]) / n,
            "sel": float(r["common_selection_s"]) / n,
        }
        tot_s = float(r["all_sections_sum_wall_elapsed_excluding_warmup"]) / n
        left = 0.0
        for pk, plbl, pcol in phases:
            v = vals[pk]
            ax.barh(yi, v, left=left, height=0.52, color=pcol, edgecolor="white", lw=0.6,
                    label=plbl if yi == 1.0 else None)
            if v >= 1.6:
                ax.text(left + 0.5 * v, yi, f"{v:.1f}s", ha="center", va="center",
                        fontsize=4.65, fontweight="bold", color="white" if pk == "mmd" else COL_INK)
            left += v
        ax.text(tot_s + 0.35, yi, f"{tot_s:.1f} s/sec", ha="left", va="center",
                fontsize=5.35, fontweight="bold", color=COL_INK)

    ax.set_yticks(ys)
    ax.set_yticklabels([s[1] for s in studies], fontsize=5.65, linespacing=1.08)
    ax.set_xlim(0.0, 18.6)
    ax.set_ylim(-0.52, 1.56)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels(["0 s", "5 s", "10 s", "15 s"])
    ax.set_xlabel("Measured CPU wall time / section (2 threads, no GPU)", fontsize=5.75, labelpad=1.8)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.02), ncol=4,
              fontsize=4.65, handlelength=0.85, handletextpad=0.22, columnspacing=0.6, frameon=False)

    # Sleek resource & assay completeness summary card directly underneath
    n_hn_ok = int((sup[sup["study"] == "GSE268014"]["n_full_h49_valid"] == 49).sum())
    n_ga_ok = int((sup[sup["study"] == "GSE270678"]["n_full_h49_valid"] == 49).sum())
    ax_s = fig.add_axes([0.556, 0.068, 0.422, 0.106])
    ax_s.set_xlim(0, 1)
    ax_s.set_ylim(0, 1)
    ax_s.axis("off")
    ax_s.plot([0, 1], [0.95, 0.95], color=COL_INK, lw=0.85)
    ax_s.plot([0, 1], [0.05, 0.05], color=COL_INK, lw=0.75)
    items = [
        (0.14, f"{n_hn_ok + n_ga_ok}/59", "Full 49/49\nHallmarks"),
        (0.39, "2", "CPU threads\n(no GPU)"),
        (0.64, "9.6–14.2 s", "Wall time\nper section"),
        (0.88, "0", "Target RNA /\ncell labels"),
    ]
    for xi, big, sub in items:
        ax_s.text(xi, 0.64, big, ha="center", va="center", fontsize=8.4, fontweight="bold", color=COL_05R)
        ax_s.text(xi, 0.25, sub, ha="center", va="center", fontsize=4.65, color=COL_MUTED, linespacing=1.12)
        if xi < 0.8:
            ax_s.plot([xi + 0.125, xi + 0.125], [0.16, 0.84], color="#E2E8F0", lw=0.6)

    fig.text(0.556, 0.428, "CPU profiling & deployment footprint", fontsize=6.95, ha="left", va="bottom", color=COL_INK)
    fig.text(0.526, 0.452, "C", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(FIG_ZIP) as zf_fig, zipfile.ZipFile(FEXT_ZIP) as zf_ext:
        draw_panel_a_oncoprint(fig, zf_fig, zf_ext)
        draw_panel_b_joint_kde(fig, zf_fig)
        draw_panel_c_resources(fig, zf_ext)

    stem = "FigS4_final"
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", OUT_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
