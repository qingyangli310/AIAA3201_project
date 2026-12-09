import unittest

import numpy as np

from aiaa3201.video import (
    clip_percentile_range,
    normalize_depth,
    validate_depth_clip,
)


class VideoProtocolTests(unittest.TestCase):
    def test_normalization_uses_frozen_clip_range(self) -> None:
        clip = np.stack(
            [
                np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32),
                np.array([[4.0, 5.0], [6.0, 7.0]], dtype=np.float32),
            ]
        )
        low, high = clip_percentile_range(clip, 0.0, 100.0)
        self.assertEqual((low, high), (0.0, 7.0))
        first = normalize_depth(clip[0], low, high)
        second = normalize_depth(clip[1], low, high)
        self.assertLess(int(first.max()), int(second.max()))

    def test_depth_clip_contract(self) -> None:
        clip = np.zeros((100, 4, 5), dtype=np.float64)
        result = validate_depth_clip(clip)
        self.assertEqual(result.shape, (100, 4, 5))
        self.assertEqual(result.dtype, np.float32)

    def test_rejects_wrong_frame_count(self) -> None:
        with self.assertRaises(ValueError):
            validate_depth_clip(np.zeros((99, 4, 5), dtype=np.float32))

    def test_normalization_clips_to_fixed_range(self) -> None:
        depth = np.array([[-1.0, 0.0, 5.0, 10.0, 11.0]], dtype=np.float32)
        normalized = normalize_depth(depth, 0.0, 10.0)
        np.testing.assert_array_equal(
            normalized, np.array([[0, 0, 128, 255, 255]], dtype=np.uint8)
        )


if __name__ == "__main__":
    unittest.main()

