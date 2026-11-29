import unittest

import numpy as np

from aiaa3201.depth_metrics import (
    EvaluationConfig,
    align_depth_sequence,
    depth_metrics,
    flow_temporal_metrics,
    valid_depth_mask,
)


class DepthMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ground_truth = np.asarray(
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[1.5, 2.5], [3.5, 4.5]],
            ],
            dtype=np.float32,
        )
        self.mask = np.ones_like(self.ground_truth, dtype=bool)

    def test_exact_prediction_has_perfect_metrics(self) -> None:
        metrics = depth_metrics(self.ground_truth, self.ground_truth, self.mask)
        self.assertAlmostEqual(metrics["abs_rel"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["delta1"], 1.0)

    def test_sequence_scale_alignment_is_global(self) -> None:
        prediction = self.ground_truth / 2.0
        aligned, parameters = align_depth_sequence(
            prediction,
            self.ground_truth,
            self.mask,
            EvaluationConfig(alignment="scale"),
        )
        np.testing.assert_allclose(aligned, self.ground_truth, rtol=1e-6)
        self.assertAlmostEqual(float(parameters["scale"]), 2.0)

    def test_inverse_scale_shift_alignment_recovers_depth(self) -> None:
        inverse_ground_truth = 1.0 / self.ground_truth
        prediction_inverse = (inverse_ground_truth - 0.1) / 1.7
        prediction = 1.0 / prediction_inverse
        aligned, parameters = align_depth_sequence(
            prediction,
            self.ground_truth,
            self.mask,
            EvaluationConfig(alignment="scale_shift_inverse"),
        )
        np.testing.assert_allclose(aligned, self.ground_truth, rtol=1e-5, atol=1e-5)
        self.assertAlmostEqual(float(parameters["inverse_scale"]), 1.7, places=5)
        self.assertAlmostEqual(float(parameters["inverse_shift"]), 0.1, places=5)

    def test_inverse_depth_input_domain_recovers_depth(self) -> None:
        inverse_prediction = (1.0 / self.ground_truth - 0.1) / 1.7
        aligned, parameters = align_depth_sequence(
            inverse_prediction,
            self.ground_truth,
            self.mask,
            EvaluationConfig(
                alignment="scale_shift_inverse",
                prediction_domain="inverse_depth",
            ),
        )
        np.testing.assert_allclose(aligned, self.ground_truth, rtol=1e-5, atol=1e-5)
        self.assertEqual(parameters["prediction_domain"], "inverse_depth")

    def test_temporal_residual_is_zero_for_exact_prediction(self) -> None:
        flow = np.zeros((1, 2, 2, 2), dtype=np.float32)
        rows = flow_temporal_metrics(
            self.ground_truth,
            self.ground_truth,
            self.mask,
            flow,
        )
        self.assertAlmostEqual(float(rows[0]["flow_temporal_residual_absrel"]), 0.0)

    def test_valid_mask_uses_range_and_supplied_mask(self) -> None:
        ground_truth = np.asarray([[[0.0, 1.0], [11.0, 2.0]]], dtype=np.float32)
        supplied = np.asarray([[[True, False], [True, True]]])
        mask = valid_depth_mask(ground_truth, 0.001, 10.0, supplied)
        expected = np.asarray([[[False, False], [False, True]]])
        np.testing.assert_array_equal(mask, expected)


if __name__ == "__main__":
    unittest.main()
