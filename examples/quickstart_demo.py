"""Quickstart demo for VirtualBiopsy geometry-only multi-core sampling."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from virtualbiopsy import ARMS, plan_sampling, read_mask, summarize

DEFAULT_MASK = Path(__file__).resolve().parent / "GSM8283897_mask.npz"
DISPLAY_NAMES = {
    "Random-feasible": "Random-feasible",
    "Maximum-coverage": "Maximum-coverage",
    "Spatially balanced sampling": "SBS",
    "M3 geometric 0.5R": "VB-0.5R",
}


def save_layout_plot(ij, mask, pitch_mm, episode, save_path: Path, cores: int) -> None:
    """Render a clean 2-panel preview of the tissue mask and selected VB-0.5R layout."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sx = pitch_mm / 2.0
    sy = math.sqrt(3.0) * pitch_mm / 2.0
    x = ij[:, 1] * sx
    y = ij[:, 0] * sy

    in_tissue = mask.astype(bool)
    layout = episode["by_method"]["M3 geometric 0.5R"]["layout"]
    sel_idx = np.asarray(layout["spot_global_indices"], dtype=int)
    centers_ij = np.asarray(layout["centers_ij"], dtype=float)
    cx = centers_ij[:, 1] * sx
    cy = centers_ij[:, 0] * sy
    core_radius = math.sqrt(3.2 / (cores * math.pi))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8), dpi=200)
    for ax in axes:
        ax.scatter(x[in_tissue], y[in_tissue], s=3.0, c="#D9DFE6", edgecolors="none", rasterized=True)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")

    axes[0].set_title("Whole-section tissue mask", fontsize=10, fontweight="bold", pad=6)
    axes[1].scatter(x[sel_idx], y[sel_idx], s=3.8, c="#0072B2", edgecolors="none", rasterized=True)
    for px, py in zip(cx, cy):
        circ = plt.Circle((px, py), core_radius, fill=False, edgecolor="#004C78", linewidth=1.2)
        axes[1].add_patch(circ)
    axes[1].set_title(
        f"VB-0.5R {cores}-core layout (ep. {episode['episode']})",
        fontsize=10,
        fontweight="bold",
        pad=6,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.8)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved preview plot to: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a quickstart VirtualBiopsy planning demo.")
    parser.add_argument("--mask", type=Path, default=DEFAULT_MASK, help="Path to geometry-only NPZ mask.")
    parser.add_argument("--slide", default=None, help="Slide identifier (defaults to mask filename stem).")
    parser.add_argument("--cores", type=int, choices=(1, 2, 3), default=3, help="Number of circular cores.")
    parser.add_argument("--pool", choices=("1x", "4x"), default="1x", help="Candidate pool scale.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Compute device.")
    parser.add_argument("--save-plot", type=Path, default=None, help="Optional output PNG for a 2-panel preview.")
    args = parser.parse_args()

    slide = args.slide or args.mask.stem.replace("_mask", "")
    ij, mask, pitch_mm = read_mask(args.mask)

    t0 = time.perf_counter()
    plan = plan_sampling(ij, mask, pitch_mm, slide=slide, layer="whole", device=args.device, expanded=(args.pool == "4x"))
    summary = summarize(plan, pool=args.pool, cores=args.cores)
    elapsed = time.perf_counter() - t0

    meta = summary["metadata"]
    area_mm2 = math.pi * (float(meta["mask_equivalent_R_mm"]) ** 2)
    edge_pct = 100.0 * float(meta["fraction_points_within_0_2mm_of_capture_mask_boundary"])

    comparable = [
        ep
        for ep in summary["episodes"]
        if ep["by_method"]["M3 geometric 0.5R"]["status"] == "COMPARABLE"
    ]

    print(f"Slide: {slide} | spots: {len(ij)} (in-tissue: {int(mask.sum())}) | pitch: {pitch_mm:.3f} mm")
    print(f"Tissue area: {area_mm2:.2f} mm^2 | R_eq: {meta['mask_equivalent_R_mm']:.2f} mm | Edge (<0.2 mm): {edge_pct:.1f}%")
    print(f"Scenario: {summary['scenario']} | pool: {args.pool} | runtime: {elapsed:.2f} s ({args.device})")
    print(f"Candidates proposed: {summary['proposed']} | legal: {summary['legal']} | unique legal: {summary['unique_legal']}")
    print(f"Comparable episodes: {len(comparable)} / {len(summary['episodes'])}")

    if comparable:
        print("\nMean objective values across comparable episodes (lower MMD^2 is better):")
        for arm in ARMS:
            mmds = [ep["by_method"][arm]["layout"]["euclidean_05R"] for ep in comparable]
            covs = [ep["by_method"][arm]["layout"]["maxcoverage_fraction"] for ep in comparable]
            print(f"  {DISPLAY_NAMES[arm]:18s}  MMD^2 = {np.mean(mmds):.6f}  |  Max-Cov = {np.mean(covs):.4f}")

        if args.save_plot is not None:
            save_layout_plot(ij, mask, pitch_mm, comparable[0], args.save_plot, args.cores)
    else:
        print("\nNo comparable episodes met the coverage threshold on this mask.")


if __name__ == "__main__":
    main()
