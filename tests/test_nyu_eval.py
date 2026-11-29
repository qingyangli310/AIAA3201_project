import unittest
import numpy as np
from nyu_data_eval import evaluate_depth, summarize


class NYUEvaluationTests(unittest.TestCase):
    def test_identity(self):
        result = evaluate_depth(np.full((480, 640), 2.), np.full((480, 640), 2.))
        self.assertEqual(result["abs_rel"], 0)
        self.assertEqual(result["rmse_m"], 0)
        self.assertEqual(result["delta1"], 1)
        self.assertEqual(result["valid_pixels"], 426 * 560)

    def test_scale_error_is_not_aligned_away(self):
        r = evaluate_depth(np.full((480, 640), 4.), np.full((480, 640), 2.))
        self.assertEqual(r["abs_rel"], 1)
        self.assertEqual(r["rmse_m"], 2)
        self.assertEqual(r["delta1"], 0)

    def test_crop_and_gt_mask(self):
        gt = np.full((480, 640), np.nan)
        gt[45, 41] = 2
        gt[44, 41] = 8  # outside crop
        gt[46, 41] = 0  # invalid GT
        r = evaluate_depth(np.full((480, 640), 2.), gt)
        self.assertEqual(r["valid_pixels"], 1)
        self.assertEqual(r["abs_rel"], 0)

    def test_clipping_and_nonfinite(self):
        r = evaluate_depth(np.full((480, 640), 20.), np.full((480, 640), 5.))
        self.assertEqual(r["rmse_m"], 5)
        with self.assertRaises(ValueError):
            evaluate_depth(np.full((480, 640), np.nan), np.ones((480, 640)))

    def test_equal_image_weight(self):
        rows = [dict(abs_rel=0, rmse_m=0, delta1=1, inference_ms=10, valid_pixels=1),
                dict(abs_rel=2, rmse_m=4, delta1=0, inference_ms=30, valid_pixels=100)]
        self.assertEqual(summarize(rows)["abs_rel"], 1)
        self.assertEqual(summarize(rows)["rmse_m"], 2)

    def test_wrong_size(self):
        with self.assertRaises(ValueError):
            evaluate_depth(np.ones((240, 320)), np.ones((480, 640)))


if __name__ == "__main__":
    unittest.main()
