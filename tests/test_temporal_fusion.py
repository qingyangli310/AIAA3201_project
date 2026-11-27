import unittest

import numpy as np

from aiaa3201.temporal_fusion import (
    FusionConfig,
    forward_backward_error,
    fuse_depth_clip,
    remap_with_flow,
)


class TemporalFusionTests(unittest.TestCase):
    def test_zero_flow_is_identity(self) -> None:
        image = np.arange(20, dtype=np.float32).reshape(4, 5)
        flow = np.zeros((4, 5, 2), dtype=np.float32)
        warped, valid = remap_with_flow(image, flow)
        np.testing.assert_allclose(warped, image)
        self.assertTrue(valid.all())

    def test_out_of_bounds_flow_is_invalid(self) -> None:
        image = np.ones((3, 4), dtype=np.float32)
        flow = np.zeros((3, 4, 2), dtype=np.float32)
        flow[..., 0] = 10.0
        _, valid = remap_with_flow(image, flow)
        self.assertFalse(valid.any())

    def test_consistent_opposite_flows_have_zero_cycle_error(self) -> None:
        forward = np.zeros((5, 6, 2), dtype=np.float32)
        backward = np.zeros((5, 6, 2), dtype=np.float32)
        error, valid = forward_backward_error(forward, backward)
        np.testing.assert_allclose(error, 0.0)
        self.assertTrue(valid.all())

    def test_config_rejects_invalid_alpha(self) -> None:
        with self.assertRaises(ValueError):
            FusionConfig(alpha=1.1).validate()

    def test_recursive_history_changes_later_output(self) -> None:
        depths = np.stack(
            [
                np.zeros((4, 5), dtype=np.float32),
                np.ones((4, 5), dtype=np.float32),
                np.ones((4, 5), dtype=np.float32),
            ]
        )
        gray = [np.zeros((4, 5), dtype=np.uint8) for _ in range(3)]
        zero = np.zeros((4, 5, 2), dtype=np.float32)
        flows = [(zero, zero), (zero, zero)]
        config = FusionConfig(
            alpha=0.5,
            fb_threshold=1000.0,
            photo_threshold=1000.0,
            depth_threshold=1000.0,
        )
        nonrecursive, _, _ = fuse_depth_clip(
            depths, gray, config, flow_pairs=flows, recursive_history=False
        )
        recursive, _, _ = fuse_depth_clip(
            depths, gray, config, flow_pairs=flows, recursive_history=True
        )
        self.assertLess(
            float(recursive["adaptive_fusion"][2].mean()),
            float(nonrecursive["adaptive_fusion"][2].mean()),
        )


if __name__ == "__main__":
    unittest.main()
