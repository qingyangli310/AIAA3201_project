import unittest

import numpy as np

from aiaa3201.advanced_temporal_fusion import (
    AdvancedFusionConfig,
    compose_flow,
    fuse_advanced_clip,
    robust_scale_shift,
)
from aiaa3201.temporal_fusion import FusionConfig


class AdvancedTemporalFusionTests(unittest.TestCase):
    def test_robust_scale_shift_recovers_affine_relation_with_outlier(self) -> None:
        source = np.arange(400, dtype=np.float32).reshape(20, 20) / 100.0
        target = 1.2 * source - 0.15
        target[0, 0] = 1000.0
        config = AdvancedFusionConfig(min_fit_pixels=20, huber_delta=0.02)
        scale, shift, diagnostics = robust_scale_shift(
            source, target, np.ones_like(source, bool), 4.0, config
        )
        self.assertAlmostEqual(scale, 1.2, places=3)
        self.assertAlmostEqual(shift, -0.15, delta=0.002)
        self.assertEqual(diagnostics["fit_fallback"], 0.0)

    def test_scale_shift_falls_back_when_mask_is_too_small(self) -> None:
        source = np.ones((4, 4), dtype=np.float32)
        config = AdvancedFusionConfig(min_fit_pixels=20)
        scale, shift, diagnostics = robust_scale_shift(
            source, source, np.ones_like(source, bool), 1.0, config
        )
        self.assertEqual((scale, shift), (1.0, 0.0))
        self.assertEqual(diagnostics["fit_fallback"], 1.0)

    def test_zero_flow_composition_is_zero(self) -> None:
        first = np.zeros((5, 6, 2), dtype=np.float32)
        second = np.zeros_like(first)
        composed, valid = compose_flow(first, second)
        np.testing.assert_allclose(composed, 0.0)
        self.assertTrue(valid.all())

    def test_bidirectional_uses_future_frame(self) -> None:
        depths = np.stack(
            [
                np.zeros((20, 20), dtype=np.float32),
                np.ones((20, 20), dtype=np.float32),
                np.full((20, 20), 2.0, dtype=np.float32),
            ]
        )
        gray = [np.zeros((20, 20), dtype=np.uint8) for _ in range(3)]
        zero = np.zeros((20, 20, 2), dtype=np.float32)
        pairs = [(zero, zero), (zero, zero)]
        base = FusionConfig(
            alpha=0.25,
            fb_threshold=1000.0,
            photo_threshold=1000.0,
            depth_threshold=1000.0,
        )
        past_only, _ = fuse_advanced_clip(
            depths,
            gray,
            pairs,
            base,
            AdvancedFusionConfig(
                scale_shift=False,
                bidirectional=False,
                boundary_protection=False,
                min_fit_pixels=20,
            ),
        )
        two_sided, _ = fuse_advanced_clip(
            depths,
            gray,
            pairs,
            base,
            AdvancedFusionConfig(
                scale_shift=False,
                bidirectional=True,
                boundary_protection=False,
                min_fit_pixels=20,
            ),
        )
        self.assertGreater(float(two_sided[0].mean()), float(past_only[0].mean()))
        self.assertGreater(float(two_sided[1].mean()), float(past_only[1].mean()))

    def test_radius_two_runs_without_recursion(self) -> None:
        depths = np.stack(
            [np.full((20, 20), index, dtype=np.float32) for index in range(5)]
        )
        gray = [np.zeros((20, 20), dtype=np.uint8) for _ in range(5)]
        zero = np.zeros((20, 20, 2), dtype=np.float32)
        pairs = [(zero, zero) for _ in range(4)]
        fused, records = fuse_advanced_clip(
            depths,
            gray,
            pairs,
            FusionConfig(
                fb_threshold=1000.0,
                photo_threshold=1000.0,
                depth_threshold=1000.0,
            ),
            AdvancedFusionConfig(
                radius=2,
                scale_shift=False,
                boundary_protection=False,
                min_fit_pixels=20,
            ),
        )
        self.assertEqual(fused.shape, depths.shape)
        self.assertEqual(records[2]["neighbors"], 4.0)


if __name__ == "__main__":
    unittest.main()
