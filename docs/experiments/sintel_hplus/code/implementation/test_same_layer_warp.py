import unittest

import cv2
import numpy as np

from aiaa3201.edge_aware_warp import warp_same_layer


def remap(image, flow):
    y, x = np.mgrid[:image.shape[0], :image.shape[1]].astype(np.float32)
    x += flow[..., 0]
    y += flow[..., 1]
    valid = (x >= 0) & (x <= image.shape[1] - 1) & (y >= 0) & (y <= image.shape[0] - 1)
    return cv2.remap(image, x, y, cv2.INTER_LINEAR), valid


class EdgeAwareWarpTests(unittest.TestCase):
    def setUp(self):
        self.neighbor = np.tile([1, 1, 4, 4], (3, 1)).astype(np.float32)
        self.flow = np.zeros((3, 4, 2), np.float32)

    def test_smooth_region_keeps_original_bilinear_result(self):
        smooth = np.tile([1, 1.02, 1.04, 1.06], (3, 1)).astype(np.float32)
        self.flow[:, 1, 0] = 0.5
        standard, standard_valid = remap(smooth, self.flow)
        output, valid, counts = warp_same_layer(smooth, self.flow, smooth, remap=remap)
        np.testing.assert_array_equal(output, standard)
        np.testing.assert_array_equal(valid, standard_valid)
        self.assertEqual(counts["mixed_samples"], 0)

    def test_crossing_edge_uses_the_current_depth_layer(self):
        self.flow[:, 1, 0] = 0.5
        standard, _ = remap(self.neighbor, self.flow)
        self.assertEqual(standard[1, 1], 2.5)
        for layer in (1.0, 4.0):
            current = np.full_like(self.neighbor, layer)
            output, valid, counts = warp_same_layer(self.neighbor, self.flow, current, remap=remap)
            self.assertEqual(output[1, 1], layer)
            self.assertTrue(valid[1, 1])
            self.assertEqual(counts["same_layer_samples"], 3)

    def test_no_matching_layer_or_too_little_support_rejects_neighbor(self):
        self.flow[:, 1, 0] = 0.5
        output, valid, counts = warp_same_layer(self.neighbor, self.flow, np.full_like(self.neighbor, 2.0), remap=remap)
        self.assertEqual(output[1, 1], 2.0)
        self.assertFalse(valid[1, 1])
        self.assertEqual(counts["rejected_samples"], 3)
        self.flow[:, 1, 0] = 0.875
        _, valid, _ = warp_same_layer(self.neighbor, self.flow, self.neighbor, remap=remap)
        self.assertFalse(valid[1, 1])


if __name__ == "__main__":
    unittest.main()
