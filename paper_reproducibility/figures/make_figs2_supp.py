"""Nature Methods (Luecken et al. 2022, scIB Fig. 3)-grade Supplementary Figure S2.

FigS2_final (180 x 192 mm):
- Panel A (Left): 2D multi-objective Pareto trade-off scatter with +/- IQR error
  crosshairs (3-core MSE reduction vs Random vs Patient rank-order fidelity).
- Panel B (Right): Authentic scIB-style Funkyheatmap ranked scorecard with rounded
  category pill banners, proportionally scaled colored squares, monochromatic
  group ramps, white #1/#2/#3 top-rank badges, and bottom scale legend.
"""
from __future__ import annotations

import os
import io
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

BENCH_ZIP = Path(os.environ.get("VB_ARCHIVE_DIR", "data/archives")) / "VIRTUALBIOPSY_FINAL_BENCHMARK_REVIEW.zip"
OUT_DIR = Path(os.environ.get("VB_OUT_DIR", "outputs/supp_figures"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4
FIG_W_MM, FIG_H_MM = 180.0, 192.0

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
    "xtick.labelsize": 5.55,
    "ytick.labelsize": 5.55,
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

METHODS = [
    ("M3 geometric 0.5R", "VB-0.5R", COL_05R, "o"),
    ("M3 geometric 1mm", "VB-1 mm", "#2B8CBE", "s"),
    ("M3 fixed Peng mm", "Peng-prior", "#56B4E9", "^"),
    ("Maximum-coverage", "Max-Cov", COL_MAXCOV, "D"),
    ("Center-based", "Center-based", "#66C2A5", "v"),
    ("Spatially balanced sampling", "SBS", COL_SBS, "P"),
    ("Max-dispersion", "Max-disp.", "#CC79A7", "X"),
    ("Edge-aware", "Edge-aware", COL_LOSS, "<"),
    ("Random-feasible", "Random", COL_RAND, ">"),
]


def compute_metrics(ba: pd.DataFrame) -> pd.DataFrame:
    sub = ba[ba["support"] == "COMMON_STRICT"].copy()
    sc_map = [
        ("FIXED_STRIP", "Strip"),
        ("FIXED_CIRCULAR_CORE", "1c"),
        ("FIXED_TWO_CORES", "2c"),
        ("FIXED_THREE_CORES", "3c"),
    ]
    rnd = sub[sub["method"] == "Random-feasible"].groupby(
        ["accession", "scenario", "signature"]
    )["method_mse"].mean()

    rows = []
    for mkey, mshort, mcol, mmk in METHODS:
        ms = sub[sub["method"] == mkey].groupby(["accession", "scenario", "signature"])["method_mse"].mean()
        merged = pd.DataFrame({"m": ms, "r": rnd}).dropna()
        merged["red_pct"] = (1.0 - merged["m"] / merged["r"]) * 100.0

        d = {"method": mkey, "label": mshort, "color": mcol, "marker": mmk}
        for sc, cname in sc_map:
            vals = merged.xs(sc, level="scenario")["red_pct"] if sc in merged.index.get_level_values("scenario") else pd.Series([0.0])
            d[cname] = float(vals.mean())

        s3 = sub[(sub["scenario"] == "FIXED_THREE_CORES") & (sub["method"] == mkey)]
        d["Rank_fid"] = (1.0 - float(s3["reversal_rate"].mean())) * 100.0
        d["Q75_fid"] = (1.0 - float(s3["classification_mismatch"].mean())) * 100.0
        # Tail protection relative to Random (higher = better)
        r3_w = float(sub[(sub["scenario"] == "FIXED_THREE_CORES") & (sub["method"] == "Random-feasible")]["worst10_mean"].mean())
        d["Tail_red"] = (1.0 - float(s3["worst10_mean"].mean()) / r3_w) * 100.0

        # LUAD 3-core cohort-specific MSE reduction vs Random
        for acc, cname in [("GSE307534", "Peng"), ("GSE273378", "Steiner"), ("GSE316274", "CMC")]:
            m_luad = merged.xs(("FIXED_THREE_CORES", acc), level=("scenario", "accession"))["red_pct"]
            d[cname] = float(m_luad.mean())

        # Cross-cohort 3-core IQR for Panel A error crosses
        c3 = merged.xs("FIXED_THREE_CORES", level="scenario").groupby("accession")["red_pct"].mean()
        rf3 = (1.0 - s3.groupby("accession")["reversal_rate"].mean()) * 100.0
        d["x_med"] = float(c3.median())
        d["x_q1"], d["x_q3"] = float(c3.quantile(0.25)), float(c3.quantile(0.75))
        d["y_med"] = float(rf3.median())
        d["y_q1"], d["y_q3"] = float(rf3.quantile(0.25)), float(rf3.quantile(0.75))
        rows.append(d)

    df = pd.DataFrame(rows)
    # Overall rank across normalized columns (multi-core + fidelity + LUAD)
    norm_cols = ["Strip", "1c", "2c", "3c", "Rank_fid", "Q75_fid", "Tail_red", "Peng", "Steiner", "CMC"]
    sc_tot = np.zeros(len(df))
    for c in norm_cols:
        lo, hi = df[c].min(), df[c].max()
        sc_tot += (df[c] - lo) / max(hi - lo, 1e-6)
    df["overall"] = sc_tot / len(norm_cols)
    df = df.sort_values("overall", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def draw_panel_a_pareto(fig: plt.Figure, df: pd.DataFrame):
    """scIB Fig. 3a-style 2D trade-off scatter with +/- IQR error crosshairs."""
    ax = fig.add_axes([0.072, 0.252, 0.312, 0.592])
    ax.grid(color=COL_GRID, lw=0.45, zorder=0)

    # Shaded Pareto corner (upper right: high MSE reduction + high rank fidelity)
    ax.axvspan(20.0, 35.0, ymin=0.62, ymax=1.0, color=COL_05R, alpha=0.055, zorder=0)
    ax.text(34.2, 95.3, "Pareto\nfrontier", ha="right", va="top", fontsize=4.85,
            fontweight="bold", color=COL_05R, alpha=0.85, linespacing=1.1)

    for _, r in df.iterrows():
        c = str(r["color"])
        is_vb = (r["label"] == "VB-0.5R")
        # Subtle crosshairs
        ax.plot([r["x_q1"], r["x_q3"]], [r["y_med"], r["y_med"]],
                color=c, lw=1.15 if is_vb else 0.75, alpha=0.65 if is_vb else 0.42, zorder=2)
        ax.plot([r["x_med"], r["x_med"]], [r["y_q1"], r["y_q3"]],
                color=c, lw=1.15 if is_vb else 0.75, alpha=0.65 if is_vb else 0.42, zorder=2)
        ax.scatter([r["x_med"]], [r["y_med"]],
                   s=64 if is_vb else 36, color=c, marker=str(r["marker"]),
                   edgecolor="white", lw=0.7 if is_vb else 0.45,
                   zorder=6 if is_vb else 4, label=f"{r['rank']}. {r['label']}")

    # Crisp legend neatly below Panel A (zero label collisions on crosshairs!)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.145), ncol=2,
              fontsize=4.95, handletextpad=0.35, columnspacing=1.05, labelspacing=0.45, frameon=False)

    ax.set_xlim(-18.0, 35.0)
    ax.set_ylim(86.2, 95.8)
    ax.set_xticks([-15, 0, 15, 30])
    ax.set_xticklabels(["−15%", "0%", "+15%", "+30%"])
    ax.set_yticks([87, 89, 91, 93, 95])
    ax.set_yticklabels(["87%", "89%", "91%", "93%", "95%"])
    ax.set_xlabel("3-core MSE reduction vs Random (median ± IQR)", fontsize=5.85, labelpad=2.2)
    ax.set_ylabel("Rank-order fidelity (100% − reversal, %)", fontsize=5.85, labelpad=1.8)

    fig.text(0.022, 0.902, "Accuracy vs rank fidelity (6 cohorts)",
             fontsize=7.0, ha="left", va="bottom", color=COL_INK)
    fig.text(0.010, 0.930, "A", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def draw_panel_b_funkyheatmap(fig: plt.Figure, df: pd.DataFrame):
    """Authentic scIB Fig. 3b Funkyheatmap ranked scorecard with top pill banners."""
    ax = fig.add_axes([0.416, 0.056, 0.568, 0.858])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    n_rows = len(df)
    y_top = 0.852
    row_h = 0.078
    row_ys = [y_top - (i + 0.5) * row_h for i in range(n_rows)]

    # Column layout (normalized 0..1)
    x_rank, x_name = 0.026, 0.062
    cols = [
        ("Strip", "Strip", 0.254, "blue"),
        ("1c", "1-core", 0.326, "blue"),
        ("2c", "2-core", 0.398, "blue"),
        ("3c", "3-core", 0.470, "blue"),
        ("Rank_fid", "Rank", 0.560, "green"),
        ("Q75_fid", "Q75", 0.632, "green"),
        ("Tail_red", "Tail", 0.704, "green"),
        ("Peng", "Peng\n(LUAD)", 0.794, "amber"),
        ("Steiner", "Steiner\n(LUAD)", 0.866, "amber"),
        ("CMC", "CMC\n(LUAD)", 0.938, "amber"),
    ]
    cmaps = {
        "blue": mpl.colormaps["Blues"],
        "green": mpl.colormaps["Greens"],
        "amber": mpl.colormaps["Oranges"],
    }

    # Top rounded category pill banners (exact scIB Fig. 3b signature!)
    pills = [
        (0.002, 0.214, "#111111", "Method"),
        (0.222, 0.284, COL_05R, "By core count"),
        (0.528, 0.212, COL_MAXCOV, "Clinical fidelity"),
        (0.762, 0.212, COL_SBS, "LUAD 3-core"),
    ]
    for px, pw, pcol, ptxt in pills:
        ax.add_patch(FancyBboxPatch(
            (px, 0.936), pw, 0.044, boxstyle="round,pad=0.0,rounding_size=0.020",
            facecolor=pcol, edgecolor="none", zorder=2,
        ))
        ax.text(px + 0.5 * pw, 0.958, ptxt, ha="center", va="center",
                fontsize=5.3, fontweight="bold", color="white", zorder=3)

    # Column labels below pills
    ax.text(x_rank, 0.892, "Rank", ha="center", va="center", fontsize=4.75, fontweight="bold", color=COL_MUTED)
    ax.text(x_name, 0.892, "Strategy", ha="left", va="center", fontsize=4.75, fontweight="bold", color=COL_MUTED)
    for _, clbl, cx, _ in cols:
        ax.text(cx, 0.892, clbl, ha="center", va="center", fontsize=4.65,
                color=COL_INK, linespacing=1.05)

    # Alternating zebra row bands
    for i, yc in enumerate(row_ys):
        if i % 2 == 0:
            ax.add_patch(Rectangle((0.0, yc - 0.48 * row_h), 0.985, 0.96 * row_h,
                                   facecolor="#F1F5F9", edgecolor="none", zorder=0))

    # Draw method rank, name + proportional colored tiles + white #1/#2/#3 badges!
    ax_aspect = (0.568 * FIG_W_MM) / (0.858 * FIG_H_MM)  # ~0.620
    for ckey, _, cx, cg in cols:
        vals = df[ckey].to_numpy(dtype=float)
        vmin, vmax = float(vals.min()), float(vals.max())
        order = np.argsort(-vals)  # descending = better
        rank_pos = np.empty_like(order)
        rank_pos[order] = np.arange(1, len(vals) + 1)
        cmap = cmaps[cg]

        for i, yc in enumerate(row_ys):
            norm = (vals[i] - vmin) / max(vmax - vmin, 1e-6)
            # Perfect squares capped to 0.056 width so crisp white gaps remain between all columns
            frac = 0.36 + 0.64 * norm
            tw = 0.056 * frac
            th = tw * ax_aspect
            rgba = cmap(0.22 + 0.68 * norm)
            rk = int(rank_pos[i])
            if rk in (1, 2, 3):
                ax.add_patch(Rectangle((cx - 0.5 * tw, yc - 0.5 * th), tw, th,
                                       facecolor="white", edgecolor="#1E293B", lw=0.75, zorder=3))
                ax.text(cx, yc, str(rk), ha="center", va="center",
                        fontsize=4.7, fontweight="bold", color="#111111", zorder=4)
            else:
                ax.add_patch(Rectangle((cx - 0.5 * tw, yc - 0.5 * th), tw, th,
                                       facecolor=rgba, edgecolor="#334155", lw=0.32, zorder=3))

    for i, yc in enumerate(row_ys):
        r = df.iloc[i]
        is_vb = (r["label"] == "VB-0.5R")
        ax.text(x_rank, yc, str(int(r["rank"])), ha="center", va="center",
                fontsize=5.2, fontweight="bold" if is_vb else "normal",
                color=COL_05R if is_vb else COL_INK)
        ax.text(x_name, yc, str(r["label"]), ha="left", va="center",
                fontsize=5.35, fontweight="bold" if is_vb else "normal",
                color=COL_05R if is_vb else COL_INK)

    # Bottom scIB-style color/size legend
    y_leg = 0.082
    ax.text(0.224, y_leg + 0.015, "Tile size & tone = relative score (normalized per metric)  ·  Framed 1 / 2 / 3 = top 3 per column",
            ha="left", va="bottom", fontsize=4.55, color=COL_MUTED)
    for g_idx, (cg, lx0) in enumerate([("blue", 0.224), ("green", 0.424), ("amber", 0.624)]):
        cmap = cmaps[cg]
        for s_i in range(6):
            frac = 0.35 + 0.65 * (s_i / 5.0)
            bh = 0.028 * frac
            bw = 0.022 * frac
            ax.add_patch(Rectangle((lx0 + s_i * 0.026, y_leg - 0.022 - 0.5 * bh), bw, bh,
                                   facecolor=cmap(0.22 + 0.68 * (s_i / 5.0)), edgecolor="#334155", lw=0.25))
    ax.text(0.790, y_leg - 0.022, "Low  →  High", ha="left", va="center", fontsize=4.55, color=COL_MUTED)

    fig.text(0.416, 0.902, "Ranked multi-criteria benchmark across 6 development cohorts",
             fontsize=7.0, ha="left", va="bottom", color=COL_INK)
    fig.text(0.398, 0.930, "B", fontsize=11, fontweight="bold", ha="left", va="bottom", color=COL_INK)


def main():
    fig = plt.figure(figsize=(FIG_W_MM * MM_TO_IN, FIG_H_MM * MM_TO_IN), dpi=300)
    with zipfile.ZipFile(BENCH_ZIP) as zf_b:
        ba = pd.read_csv(io.BytesIO(zf_b.read("results/BENCH_AGGREGATE.csv")))
    df = compute_metrics(ba)
    draw_panel_a_pareto(fig, df)
    draw_panel_b_funkyheatmap(fig, df)

    stem = "FigS2_final"
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=450)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.svg")
    fig.savefig(OUT_DIR / f"{stem}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("DONE ->", OUT_DIR / f"{stem}.png")


if __name__ == "__main__":
    main()
