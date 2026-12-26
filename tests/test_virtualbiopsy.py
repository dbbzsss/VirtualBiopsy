"""Unit tests for VirtualBiopsy geometry-only planning and post-lock assessment."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from virtualbiopsy import (
    ARMS,
    build_color_repr,
    build_morph_repr,
    combine_geom_morph_scores,
    compute_discordance_stats,
    compute_equivalent_radius_mm,
    compute_grts_scores,
    compute_kernel_mmd_sq,
    compute_kmeans_scores,
    export_cores_to_qupath_geojson,
    ij_to_xy_mm,
    loss49,
    operation_plan,
    oracle49,
    pick_min_tiebreak,
    plan_sampling,
    read_mask,
    score_linear_signature,
    summarize,
    validate_qupath_geojson,
)
from virtualbiopsy.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_MASK = REPO_ROOT / "examples" / "synthetic_Visium_mask.npz"
REAL_MASK = REPO_ROOT / "examples" / "GSM8283897_mask.npz"


class TestVirtualBiopsy(unittest.TestCase):
    def test_read_mask_valid_and_rejects_rna(self) -> None:
        ij, mask, pitch = read_mask(SYNTHETIC_MASK)
        self.assertEqual(ij.ndim, 2)
        self.assertEqual(ij.shape[1], 2)
        self.assertEqual(mask.shape, (len(ij),))
        self.assertGreater(float(pitch), 0.0)

        ij_r, mask_r, pitch_r = read_mask(REAL_MASK)
        self.assertEqual(len(ij_r), 4992)
        self.assertEqual(int(mask_r.sum()), 4048)
        self.assertAlmostEqual(float(pitch_r), 0.1, places=6)

        with tempfile.TemporaryDirectory() as td:
            bad_path = Path(td) / "mask_with_rna.npz"
            np.savez(
                bad_path,
                ij=ij,
                mask=mask,
                pitch_mm=pitch,
                counts=np.zeros((len(ij), 2), dtype=np.float32),
            )
            with self.assertRaises(ValueError):
                read_mask(bad_path)

    def test_deterministic_planning_synthetic(self) -> None:
        ij, mask, pitch = read_mask(SYNTHETIC_MASK)
        p1 = plan_sampling(ij, mask, pitch, slide="synthetic", layer="whole", device="cpu", expanded=False)
        p2 = plan_sampling(ij, mask, pitch, slide="synthetic", layer="whole", device="cpu", expanded=False)

        for cores in (1, 2, 3):
            s1 = summarize(p1, "1x", cores)
            s2 = summarize(p2, "1x", cores)
            self.assertEqual(s1["proposed"], s2["proposed"])
            self.assertEqual(s1["legal"], s2["legal"])
            for ep1, ep2 in zip(s1["episodes"], s2["episodes"]):
                for arm in ARMS:
                    l1 = ep1["by_method"][arm]["layout"]
                    l2 = ep2["by_method"][arm]["layout"]
                    if l1 is None:
                        self.assertIsNone(l2)
                    else:
                        self.assertEqual(l1["draw_id"], l2["draw_id"])
                        self.assertAlmostEqual(l1["euclidean_05R"], l2["euclidean_05R"], places=12)

    def test_real_visium_mask_planning(self) -> None:
        ij, mask, pitch = read_mask(REAL_MASK)
        plan = plan_sampling(ij, mask, pitch, slide="GSM8283897", layer="whole", device="cpu", expanded=False)
        summary = summarize(plan, "1x", 3)
        comparable = [
            ep
            for ep in summary["episodes"]
            if ep["by_method"]["M3 geometric 0.5R"]["status"] == "COMPARABLE"
        ]
        self.assertGreater(len(comparable), 0)

        vb_mmd = np.mean([ep["by_method"]["M3 geometric 0.5R"]["layout"]["euclidean_05R"] for ep in comparable])
        mc_mmd = np.mean([ep["by_method"]["Maximum-coverage"]["layout"]["euclidean_05R"] for ep in comparable])
        rnd_mmd = np.mean([ep["by_method"]["Random-feasible"]["layout"]["euclidean_05R"] for ep in comparable])

        self.assertLessEqual(vb_mmd, mc_mmd + 1e-12)
        self.assertLessEqual(vb_mmd, rnd_mmd + 1e-12)

    def test_custom_operation_plan_strip_and_circle(self) -> None:
        ij, mask, pitch = read_mask(SYNTHETIC_MASK)
        strip_res = operation_plan(ij, mask, pitch, "synthetic", "whole", 1, 3.2, "strip", "cpu")
        self.assertTrue(strip_res["engineering_only_not_registered"])
        self.assertEqual(strip_res["shape"], "strip")
        self.assertEqual(strip_res["cores"], 1)

        circ_res = operation_plan(ij, mask, pitch, "synthetic", "whole", 2, 2.4, "circle", "cpu")
        self.assertEqual(circ_res["shape"], "circle")
        self.assertEqual(circ_res["cores"], 2)

    def test_loss49_and_oracle49(self) -> None:
        names = [f"HALLMARK_P{i:02d}" for i in range(49)]
        ref = np.zeros(49, dtype=float)
        sd = np.full(49, 2.0, dtype=float)
        win = np.vstack(
            [
                np.full(49, 2.0),   # standardized err = 1.0 -> MSE = 1.0
                np.full(49, 0.5),   # standardized err = 0.25 -> MSE = 0.0625
                np.full(49, 4.0),   # standardized err = 2.0 -> MSE = 4.0
            ]
        )
        errs = loss49(win, ref, sd, names, names)
        np.testing.assert_allclose(errs, [1.0, 0.0625, 4.0], atol=1e-12)

        orc = oracle49(win, ref, sd, names, names, [10, 20, 30])
        self.assertEqual(orc["candidate_id"], 20)
        self.assertAlmostEqual(orc["MSE"], 0.0625, places=12)
        self.assertFalse(orc["deployable"])
        self.assertEqual(orc["n_programs"], 49)

    def test_cli_plan_subcommand(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "plan_out.json"
            cli_main(
                [
                    "plan",
                    "--mask",
                    str(SYNTHETIC_MASK),
                    "--slide",
                    "synthetic",
                    "--cores",
                    "2",
                    "--pool",
                    "1x",
                    "--device",
                    "cpu",
                    "--output",
                    str(out_path),
                ]
            )
            data = json.loads(out_path.read_text(encoding="utf-8"))
            for key in ("scenario", "pool", "metadata", "episodes"):
                self.assertIn(key, data)
            self.assertEqual(data["pool"], "1x")

    def test_vb_hist_and_baseline_utilities(self) -> None:
        rng = np.random.default_rng(42)
        n_mask = 60
        emb = rng.normal(size=(n_mask, 32)).astype(np.float32)
        morph = build_morph_repr(emb, pca_dim=None, l2_norm=True)
        np.testing.assert_allclose(np.linalg.norm(morph, axis=1), 1.0, atol=1e-5)
        morph_pca = build_morph_repr(emb, pca_dim=8, l2_norm=True)
        self.assertEqual(morph_pca.shape, (n_mask, 8))

        color_feat = build_color_repr(rng.normal(loc=100.0, scale=15.0, size=(n_mask, 24)))
        np.testing.assert_allclose(np.linalg.norm(color_feat, axis=1), 1.0, atol=1e-5)

        cands = [np.arange(0, 12), np.arange(10, 22), np.arange(0, 60, 5), np.arange(20, 32)]
        morph_mmd, ell = compute_kernel_mmd_sq(morph, cands, n_mask=n_mask, device="cpu")
        self.assertGreater(ell, 0.0)
        self.assertTrue(np.isfinite(morph_mmd).all())
        self.assertTrue((morph_mmd >= -1e-6).all())

        ij = np.array([[2 * (i // 6), 2 * (i % 6)] for i in range(n_mask)], dtype=np.int64)
        xy = ij_to_xy_mm(ij, pitch_mm=0.1)
        r_eq = compute_equivalent_radius_mm(n_mask, pitch_mm=0.1)
        geom_mmd, _ = compute_kernel_mmd_sq(xy, cands, n_mask=n_mask, device="cpu", ell_override=0.5 * r_eq)
        pool_idx = np.arange(len(cands))
        obj = combine_geom_morph_scores(geom_mmd, morph_mmd, pool_idx, alpha=0.75)
        best = pick_min_tiebreak(pool_idx, obj, geom_mmd=geom_mmd)
        self.assertIn(best, pool_idx.tolist())

        grts = compute_grts_scores(xy, cands, n_cores=2)
        self.assertEqual(grts.shape, (len(cands),))
        self.assertTrue(np.isfinite(grts).all())

        centers_ij = np.stack([ij[:2], ij[2:4], ij[4:6], ij[6:8]], axis=0)
        km_scores = compute_kmeans_scores(xy, centers_ij, n_cores=2, valid_mask=np.ones(4, dtype=bool))
        self.assertTrue(np.isfinite(km_scores).all())

    def test_signature_scoring_and_discordance(self) -> None:
        counts = np.array([[10, 0, 5], [10, 20, 5]], dtype=np.float64)
        totals = np.array([100.0, 100.0], dtype=np.float64)
        w = np.array([0.5, 0.5, 0.0], dtype=np.float64)
        s = score_linear_signature(counts, totals, w)
        expected = 0.5 * np.log1p(1e4 * 20.0 / 200.0) + 0.5 * np.log1p(1e4 * 20.0 / 200.0)
        self.assertAlmostEqual(s, expected, places=10)

        ref = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 1.0])
        pred = np.array([0.12, 0.18, 0.45, 0.55, 0.82, 0.95])
        st = compute_discordance_stats(ref, pred, cut_med=0.5, q_thirds=(0.3, 0.7), cut_q75=0.75)
        self.assertEqual(st["n"], 6)
        self.assertAlmostEqual(st["spearman"], 1.0, places=10)
        self.assertAlmostEqual(st["flip_tertile"], 0.0, places=10)

    def test_qupath_geojson_export_and_shipped_examples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_fp = Path(td) / "test_tma.geojson"
            export_cores_to_qupath_geojson(
                out_path=out_fp,
                slide_id="SYNTH01",
                core_centers_px=np.array([[200.0, 200.0], [400.0, 250.0], [300.0, 450.0]]),
                core_radius_px=40.0,
                um_per_px=14.5,
                method_name="VB_Hist",
                tissue_bbox_px=(50.0, 50.0, 600.0, 600.0),
            )
            res = validate_qupath_geojson(out_fp)
            self.assertEqual(res["n_cores"], 3)
            self.assertEqual(res["status"], "VALID")

        qdir = REPO_ROOT / "examples" / "qupath_tma"
        geojsons = sorted(qdir.glob("*.geojson"))
        self.assertEqual(len(geojsons), 15)
        for gfp in geojsons:
            res = validate_qupath_geojson(gfp)
            self.assertEqual(res["n_cores"], 3)
            self.assertEqual(res["status"], "VALID")

    def test_reproducibility_locks_and_he_qc_ledger(self) -> None:
        locks_dir = REPO_ROOT / "paper_reproducibility" / "locks"
        spec = json.loads((locks_dir / "VB_HIST_FROZEN_SPEC.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["winner_name"], "VB-Hist_ms_raw_a0.75")
        self.assertEqual(spec["alpha"], 0.75)
        self.assertEqual(spec["fm_model_id"], "owkin/phikon-v2")
        self.assertFalse(spec["external_cohorts_accessed"])

        fm = json.loads((locks_dir / "FM_METADATA.json").read_text(encoding="utf-8"))
        self.assertEqual(fm["n_embedded"], 183)
        self.assertFalse(fm["rna_accessed"])

        clin = json.loads((locks_dir / "CLINICAL_SIGNATURES_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertEqual(len(clin["signatures"]), 8)

        imm = json.loads((locks_dir / "IMMUNO_SIGNATURES_REGISTRY.json").read_text(encoding="utf-8"))
        self.assertEqual(len(imm["signatures"]), 6)

        qc_path = REPO_ROOT / "paper_reproducibility" / "qc" / "HE_QC_LEDGER.csv"
        with qc_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 183)
        min_frac = min(float(r["frac_in_bounds"]) for r in rows)
        self.assertGreaterEqual(min_frac, 0.99)


if __name__ == "__main__":
    unittest.main()
