"""Small regression checks for the generated analysis artefacts."""

from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = json.loads(
            (ROOT / "results" / "summary.json").read_text(encoding="utf-8")
        )

    def test_profile_matches_validated_dataset(self) -> None:
        profile = self.summary["profile"]
        self.assertEqual(profile["nodes"], 7624)
        self.assertEqual(profile["edges"], 27806)
        self.assertEqual(profile["unique_artists"], 7842)
        self.assertEqual(profile["users_without_artists"], 173)
        self.assertEqual(profile["connected_components"], 1)

    def test_group_shares_sum_to_one(self) -> None:
        with (ROOT / "results" / "group_summary.csv").open(
            encoding="utf-8-sig", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 18)
        self.assertAlmostEqual(sum(float(row["share"]) for row in rows), 1.0, places=10)
        self.assertEqual(sum(int(row["n"]) for row in rows), 7624)

    def test_best_model_is_consistent(self) -> None:
        model = self.summary["model"]
        best = model["best_result"]
        self.assertEqual((model["best_model"], model["best_feature_set"]), ("逻辑回归", "兴趣+网络"))
        self.assertEqual(max(row["macro_f1"] for row in model["model_results"]), best["macro_f1"])
        self.assertEqual(max(row["cv_macro_f1"] for row in model["model_results"]), best["cv_macro_f1"])
        self.assertGreater(best["accuracy"], 0.87)
        self.assertGreater(best["macro_f1"], 0.77)
        # 固定最终单线程运行结果，防止数值漂移被宽松阈值掩盖。
        self.assertAlmostEqual(best["accuracy"], 0.8734426229508196, delta=1e-9)
        self.assertAlmostEqual(best["macro_f1"], 0.7797526331429045, delta=1e-9)
        self.assertAlmostEqual(best["cv_macro_f1"], 0.803547658734968, delta=1e-9)
        self.assertEqual(model["train_size"] + model["test_size"], 7624)
        self.assertEqual(model["tuning_candidate_count"], 54)
        self.assertGreater(model["accuracy_baseline_most_frequent"], 0.20)
        self.assertGreater(model["macro_f1_baseline_most_frequent"], 0.01)

    def test_modality_permutation_has_two_blocks(self) -> None:
        rows = {row["permuted_block"]: row for row in self.summary["model"]["modality_permutation"]}
        self.assertEqual(set(rows), {"兴趣特征", "网络特征"})
        for row in rows.values():
            self.assertEqual(row["repeats"], 10)
            self.assertGreater(row["mean_drop"], 0)

    def test_zero_artist_subgroup_is_reported(self) -> None:
        subgroup = self.summary["model"]["zero_artist_subgroup"]
        rows = {row["feature_set"]: row for row in subgroup["models"]}
        self.assertEqual(subgroup["test_users"], 35)
        self.assertEqual(rows["兴趣特征"]["unique_predictions"], 1)
        self.assertGreater(rows["兴趣+网络"]["unique_predictions"], 1)
        self.assertGreater(rows["兴趣+网络"]["accuracy"], rows["兴趣特征"]["accuracy"])

    def test_six_figures_exist(self) -> None:
        figures = sorted((ROOT / "figures").glob("fig0*.png"))
        self.assertEqual(len(figures), 6)
        self.assertTrue(all(path.stat().st_size > 50_000 for path in figures))


if __name__ == "__main__":
    unittest.main()
