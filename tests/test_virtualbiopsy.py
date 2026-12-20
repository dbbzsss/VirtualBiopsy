"""Unit tests for VirtualBiopsy geometry-only planning and post-lock assessment."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from virtualbiopsy import (
    ARMS,
    loss49,
    operation_plan,
    oracle49,
    plan_sampling,
    read_mask,
    summarize,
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


if __name__ == "__main__":
    unittest.main()
