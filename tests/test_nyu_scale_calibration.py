import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import nyu_scale_calibration as cal


class Depths:
    def __init__(self, samples):
        self.samples = samples
        self.read_ids = []

    def __getitem__(self, image_id):
        self.read_ids.append(image_id)
        return self.samples[image_id].T  # Raises if unpermitted GT is accessed.


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "predictions"
        self.run.mkdir()

    def save(self, image_id, value):
        folder = self.run / f"{image_id:04d}"
        folder.mkdir(exist_ok=True)
        np.save(folder / "pred_depth_m.npy", np.full((480, 640), value))

    def test_split_is_reproducible_complete_disjoint(self):
        fit, val = cal.split_development(range(795))
        self.assertEqual((len(fit), len(val)), (636, 159))
        self.assertFalse(set(fit) & set(val))
        self.assertEqual(set(fit + val), set(range(795)))
        self.assertEqual((fit, val), cal.split_development(list(reversed(range(795)))))

    def test_equal_image_weight_and_course_mask(self):
        self.save(0, 2.)
        self.save(1, 2.)
        sparse = np.full((480, 640), np.nan)
        sparse[45, 41] = 4.
        sparse[44, 41] = 1.  # Excluded by crop.
        sparse[46, 41] = 10.  # Excluded by strict GT range.
        sparse[47, 41] = 0.  # Excluded by strict GT range.
        dataset = {"depths": Depths({0: sparse, 1: np.full((480, 640), 2.)})}
        curve = cal.search_curve(dataset, self.run, [0, 1], np.array([1., 2.]))
        np.testing.assert_allclose(curve, [0.25, 0.5])
        self.assertEqual(cal.select_scale(curve, np.array([1., 2.]))[0], 1.)
        rows, summary = cal.comparison(dataset, self.run, [0, 1], 1., "validation")
        self.assertEqual(rows[0]["valid_pixels"], 1)
        self.assertEqual(summary["abs_rel"]["baseline"], 0.25)

    def test_raw_scaling_and_invalid_prediction(self):
        self.save(0, 12.)
        dataset = {"depths": Depths({0: np.full((480, 640), 6.)})}
        _, summary = cal.comparison(dataset, self.run, [0], 0.5, "test")
        self.assertEqual(summary["rmse_m"]["calibrated"], 0.)
        self.assertEqual(np.load(self.run / "0000/pred_depth_m.npy")[0, 0], 12.)
        self.save(0, np.nan)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            cal.search_curve(dataset, self.run, [0])

    def test_full_workflow_refits_and_test_never_searches(self):
        splits = {"train": np.arange(5), "test": np.arange(5, 7)}
        fit_ids, val_ids = cal.split_development(range(5))
        # Controlled curves below distinguish fit-only and all-development scales.
        depths = {i: np.full((480, 640), 2. if i in fit_ids else 4.) for i in range(5)}
        config = dict(status="complete", split="train", image_ids=list(range(5)),
                      completed_images=5, model="fixture", model_commit="abc",
                      resolution_level=3, precision="float32")
        cal.write_json(self.run / "run.json", config)
        for i in range(5):
            self.save(i, 2.)
        original = {i: (self.run / f"{i:04d}/pred_depth_m.npy").read_bytes() for i in range(5)}
        data = Depths(depths)
        out = self.root / "calibration"
        fit_curve = np.ones(61)
        fit_curve[20], fit_curve[60] = 0.2, 0.21
        val_curve = np.ones(61)
        val_curve[20], val_curve[60] = 1., 0.
        calls = []

        def search(dataset, run, ids):
            calls.append(list(ids))
            if ids == fit_ids:
                self.assertFalse(data.read_ids)
                return fit_curve
            self.assertEqual(ids, val_ids)
            self.assertTrue((out / "validation_summary.json").exists())
            return val_curve

        argv = ["calibrate", "fit", "--run-dir", str(self.run), "--output", str(out)]
        with patch.object(sys, "argv", argv), patch.object(cal, "load_splits", return_value=splits), \
                patch.object(cal.h5py, "File") as file, patch.object(cal, "search_curve", side_effect=search):
            file.return_value.__enter__.return_value = {"depths": data}
            cal.main()
        artifact = json.loads((out / "scale_calibration.json").read_text())
        self.assertEqual(artifact["holdout"]["scale"], 1.)
        self.assertEqual(artifact["scale"], 2.)
        self.assertEqual(calls, [fit_ids, val_ids])
        self.assertTrue(set(data.read_ids) <= set(range(5)))
        for i in range(5):
            self.assertEqual(original[i], (self.run / f"{i:04d}/pred_depth_m.npy").read_bytes())
        config.update(split="test", image_ids=[5, 6], completed_images=2)
        cal.write_json(self.run / "run.json", config)
        for i in [5, 6]:
            self.save(i, 2.)
        test_data = Depths({i: np.full((480, 640), 4.) for i in [5, 6]})
        test_out = self.root / "test_results"
        argv = ["calibrate", "evaluate-test", "--run-dir", str(self.run), "--output", str(test_out),
                "--calibration", str(out / "scale_calibration.json")]
        with patch.object(sys, "argv", argv), patch.object(cal, "load_splits", return_value=splits), \
                patch.object(cal.h5py, "File") as file, patch.object(cal, "search_curve") as search:
            file.return_value.__enter__.return_value = {"depths": test_data}
            cal.main()
            search.assert_not_called()
        result = json.loads((test_out / "test_summary.json").read_text())
        self.assertEqual(result["abs_rel"]["calibrated"], 0.)
        self.assertEqual(test_data.read_ids, [5, 6])
        config["resolution_level"] = 9
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            cal.load_calibration(out / "scale_calibration.json", splits, config)

    def test_reject_test_and_incomplete_development(self):
        splits = {"train": np.arange(795)}
        cal.write_json(self.run / "run.json", dict(status="complete", split="test"))
        with self.assertRaisesRegex(ValueError, "never accepts test"):
            cal.validate_run(self.run, splits, "train")
        cal.write_json(self.run / "run.json", dict(status="complete", split="train", image_ids=[0]))
        with self.assertRaisesRegex(ValueError, "entire official"):
            cal.validate_run(self.run, splits, "train")


if __name__ == "__main__":
    unittest.main()
