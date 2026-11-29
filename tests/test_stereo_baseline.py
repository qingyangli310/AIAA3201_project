import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from stereo_baseline import disparity_to_depth, evaluate_disparity, read_pfm


class StereoMathTests(unittest.TestCase):
    def test_middlebury_pfm_byte_order_orientation_and_scale(self):
        expected = np.array([[1, 2, 3], [4, 5, np.inf]], dtype=np.float32)
        for endian, scale in [("<", -0.003922), (">", 0.003922)]:
            payload = (f"Pf\n3 2\n{scale}\n".encode("ascii")
                       + np.flipud(expected).astype(endian + "f4").tobytes())
            with patch.object(Path, "open", return_value=io.BytesIO(payload)):
                np.testing.assert_array_equal(read_pfm("memory.pfm"), expected)

    def test_depth_units_offset_and_invalid_values(self):
        disp = np.array([[0, 10, -1, np.nan]], dtype=np.float32)
        depth = disparity_to_depth(disp, focal=1000, baseline_mm=100, doffs=10)
        np.testing.assert_allclose(depth[0, :2], [10, 5])
        self.assertTrue(np.isnan(depth[0, 2:]).all())
        self.assertTrue(np.isnan(disparity_to_depth(
            np.array([[0]], dtype=np.float32), 1000, 100, 0)).all())

    def test_identity(self):
        gt = np.array([[1, 2], [0, np.inf]], dtype=np.float32)
        result = evaluate_disparity(gt, gt)
        self.assertEqual(result["mae_px"], 0)
        self.assertEqual(result["valid_ratio"], 1)
        self.assertEqual(result["gt_valid_pixels"], 2)

    def test_coverage_denominator_and_zero_prediction(self):
        gt = np.array([[1, 2, 3, 0, np.inf]], dtype=np.float32)
        pred = np.array([[0, 4, -1, 100, 100]], dtype=np.float32)
        result = evaluate_disparity(pred, gt)
        self.assertAlmostEqual(result["valid_ratio"], 2 / 3)
        self.assertEqual(result["mae_px"], 1.5)

    def test_no_predictions_is_not_zero_error(self):
        result = evaluate_disparity(np.array([[-1.0]]), np.array([[2.0]]))
        self.assertIsNone(result["mae_px"])
        self.assertEqual(result["valid_ratio"], 0)

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_disparity(np.ones((2, 1)), np.ones((1, 2)))


if __name__ == "__main__":
    unittest.main()
