import unittest
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from nyu_postprocess import split_development, fit_scale, compare, validate_run


class PostprocessTests(unittest.TestCase):
    def test_test_split_rejected_before_reading_gt(self):
        with patch.object(Path, "read_text", return_value=json.dumps(dict(status="complete", split="test"))):
            root = Path("unused")
            with self.assertRaisesRegex(ValueError, "test GT is forbidden"):
                validate_run(root, root / "nonexistent_data")

    def test_split_disjoint_reproducible(self):
        fit, val = split_development(list(range(100)))
        self.assertEqual((len(fit), len(val)), (80, 20))
        self.assertFalse(set(fit) & set(val))
        self.assertEqual(set(fit + val), set(range(100)))
        self.assertEqual((fit, val), split_development(list(reversed(range(100)))))

    def test_known_scale_and_unchanged_predictions(self):
        pred = np.full((480, 640), 2.)
        gt = np.full_like(pred, 3.)
        scale, _ = fit_scale([(pred, gt)], [1., 1.5, 2.])
        self.assertEqual(scale, 1.5)
        rows, summary = compare({1: (pred, gt)}, scale, "fit")
        self.assertEqual(summary["abs_rel"]["calibrated"], 0)
        np.testing.assert_array_equal(pred, np.full_like(pred, 2.))

    def test_holdout_can_get_worse(self):
        pred = np.full((480, 640), 2.)
        scale, _ = fit_scale([(pred, pred * 1.5)], [1., 1.5])
        _, result = compare({3: (pred, pred)}, scale, "validation")
        self.assertGreater(result["abs_rel"]["delta_after_minus_before"], 0)

    def test_scale_before_clip(self):
        pred = np.full((480, 640), 12.)
        gt = np.full_like(pred, 6.)
        scale, _ = fit_scale([(pred, gt)], [0.5, 1.])
        self.assertEqual(scale, 0.5)


if __name__ == "__main__":
    unittest.main()
