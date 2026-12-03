"""The shot table, the time split, the features, the reproducible metrics and the saved notebook."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from xglab import cli, derive, model, source

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "data" / "shots.csv.gz"
SHOTS = model.load(TABLE)
RESULT = model.run(SHOTS)
KEPT = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))


class ShotTable(unittest.TestCase):
    def test_the_table_matches_its_pinned_checksum(self) -> None:
        text = derive.read_text(TABLE)
        self.assertEqual(derive.content_sha256(text), cli.pinned_sha256(ROOT / "data" / "shots.csv.sha256"))

    def test_the_table_has_the_documented_shape(self) -> None:
        self.assertEqual(list(SHOTS.columns), list(derive.COLUMNS))
        self.assertEqual(len(SHOTS), 43_078)
        self.assertEqual(set(SHOTS["competition"]), set(derive.COMPETITIONS))
        self.assertTrue(SHOTS["event_id"].is_unique)
        self.assertTrue(SHOTS["goal"].isin([0, 1]).all() and SHOTS["header"].isin([0, 1]).all())
        self.assertTrue(SHOTS["x"].between(0, 100).all() and SHOTS["y"].between(0, 100).all())

    def test_a_tiny_archive_is_derived_as_documented(self) -> None:
        events = [
            {
                "id": 3,
                "matchId": 1,
                "eventId": 10,
                "matchPeriod": "2H",
                "eventSec": 5.0,
                "positions": [{"x": 90, "y": 50}, {"x": 100, "y": 100}],
                "tags": [{"id": 101}, {"id": 403}],
            },
            {
                "id": 2,
                "matchId": 1,
                "eventId": 8,
                "matchPeriod": "1H",
                "eventSec": 1.0,
                "positions": [{"x": 40, "y": 40}],
                "tags": [],
            },
            {
                "id": 1,
                "matchId": 1,
                "eventId": 10,
                "matchPeriod": "1H",
                "eventSec": 9.0,
                "positions": [{"x": 80, "y": 30}, {"x": 0, "y": 0}],
                "tags": [{"id": 402}],
            },
        ]
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            with zipfile.ZipFile(raw / "events.zip", "w") as archive:
                for competition in derive.COMPETITIONS:
                    archive.writestr(
                        f"events_{competition}.json", json.dumps(events if competition == "England" else [])
                    )
            with zipfile.ZipFile(raw / "matches.zip", "w") as archive:
                for competition in derive.COMPETITIONS:
                    matches = (
                        [{"wyId": 1, "dateutc": "2017-08-11 18:45:00"}] if competition == "England" else []
                    )
                    archive.writestr(f"matches_{competition}.json", json.dumps(matches))
            rows = derive.shot_rows(raw)
        self.assertEqual(
            rows,
            [
                [1, 1, "England", "2017-08-11 18:45:00", "1H", 80, 30, 0, 0],
                [3, 1, "England", "2017-08-11 18:45:00", "2H", 90, 50, 1, 1],
            ],
        )

    def test_a_source_file_with_another_checksum_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for item in source.FILES:
                (Path(folder) / item.name).write_bytes(b"not the original")
            with self.assertRaises(source.SourceError):
                source.verify(Path(folder))


class SplitAndFeatures(unittest.TestCase):
    def test_earlier_matches_train_and_later_matches_test(self) -> None:
        parts = model.split(SHOTS)
        self.assertLess(parts.train["kickoff_utc"].max(), model.CUTOFF)
        self.assertGreaterEqual(parts.test["kickoff_utc"].min(), model.CUTOFF)
        self.assertEqual(set(parts.train["match_id"]) & set(parts.test["match_id"]), set())
        self.assertEqual(set(parts.train["competition"]) | set(parts.test["competition"]), set(model.LEAGUES))
        self.assertGreaterEqual(parts.world_cup["kickoff_utc"].min(), "2018-06-01")

    def test_distance_and_angle_follow_the_pitch_geometry(self) -> None:
        spot = pd.DataFrame({"x": [100 - 11 / 1.05], "y": [50]})
        features = model.add_features(spot)
        self.assertAlmostEqual(features["distance_m"][0], 11.0, places=9)
        self.assertAlmostEqual(features["angle_rad"][0], 2 * math.atan(3.66 / 11), places=9)
        line = model.add_features(pd.DataFrame({"x": [100], "y": [50]}))
        self.assertAlmostEqual(line["angle_rad"][0], math.pi, places=9)


class Metrics(unittest.TestCase):
    def test_the_metrics_reproduce_the_kept_results(self) -> None:
        fresh = model.metrics(RESULT)
        self.assertEqual(fresh["cutoff_utc"], KEPT["cutoff_utc"])
        for part in ("train", "test", "world_cup_2018"):
            for key in ("shots", "goals"):
                self.assertEqual(fresh[part][key], KEPT[part][key])
            for key in ("expected_goals", "brier_model", "brier_baseline", "brier_skill", "goals_vs_xg_z"):
                with self.subTest(part=part, key=key):
                    self.assertAlmostEqual(
                        fresh[part][key], KEPT[part][key], delta=1e-3 * max(1, abs(KEPT[part][key]))
                    )

    def test_the_baseline_brier_score_is_the_rate_formula_on_training_data(self) -> None:
        rate = RESULT.base_rate
        self.assertAlmostEqual(RESULT.train.brier_baseline, rate * (1 - rate), places=12)

    def test_the_model_beats_the_constant_baseline_on_later_matches(self) -> None:
        self.assertLess(RESULT.test.brier_model, RESULT.test.brier_baseline)
        self.assertGreater(RESULT.test.skill, 0.05)

    def test_xg_sums_to_the_goals_on_the_training_shots(self) -> None:
        self.assertAlmostEqual(RESULT.train.expected_goals, RESULT.train.goals, delta=0.5)

    def test_the_calibration_bins_cover_every_test_shot(self) -> None:
        table = RESULT.test.calibration
        self.assertEqual(int(table["shots"].sum()), RESULT.test.shots)
        self.assertEqual(int(table["goals"].sum()), RESULT.test.goals)
        self.assertTrue(
            np.all(table["low"] <= table["goal_rate"]) and np.all(table["goal_rate"] <= table["high"])
        )

    def test_evaluate_prints_the_documented_summary(self) -> None:
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(ROOT):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli.main(["evaluate", "--results", folder, "--plot", str(Path(folder) / "plot.png")])
            self.assertEqual(status, 0)
            self.assertTrue((Path(folder) / "plot.png").stat().st_size > 10_000)
        self.assertIn("Test, from the cutoff on      19,912   2,177", output.getvalue())


class Notebook(unittest.TestCase):
    def test_the_notebook_keeps_its_outputs(self) -> None:
        notebook = json.loads((ROOT / "notebooks" / "xg_calibration.ipynb").read_text(encoding="utf-8"))
        outputs = [
            output for cell in notebook["cells"] if cell["cell_type"] == "code" for output in cell["outputs"]
        ]
        self.assertTrue(any("image/png" in output.get("data", {}) for output in outputs))
        shown = json.dumps(outputs)
        self.assertIn(f"{KEPT['test']['brier_model']}", shown)
        self.assertIn("43,078 shots in 1,941 matches", shown)


if __name__ == "__main__":
    unittest.main()
