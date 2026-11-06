import unittest

from tennis_style.court import (
    SINGLES_WIDTH_M,
    calibrate,
    court_to_pixel,
    in_valid_region,
    pixel_to_court,
    side_of,
    zone_of,
)


class CourtTests(unittest.TestCase):
    def test_rectangle_maps_corners_and_center(self):
        width, height = 823, 2377
        points = [(0, height - 1), (width - 1, height - 1), (width - 1, 0), (0, 0)]
        result = calibrate(points, (width, height))
        self.assertTrue(result["ok"], result["message"])
        self.assertTrue(result["reliable"], result["warnings"])
        homography = result["homography"]
        near = pixel_to_court(homography, 0, height - 1)
        far = pixel_to_court(homography, 0, 0)
        self.assertAlmostEqual(near[0], 0, delta=0.05)
        self.assertAlmostEqual(near[1], 0, delta=0.05)
        self.assertAlmostEqual(far[1], 23.77, delta=0.05)
        center = pixel_to_court(homography, (width - 1) / 2, (height - 1) / 2)
        self.assertAlmostEqual(center[0], SINGLES_WIDTH_M / 2, delta=0.15)
        self.assertAlmostEqual(center[1], 23.77 / 2, delta=0.2)
        back = court_to_pixel(homography, SINGLES_WIDTH_M, 0)
        self.assertAlmostEqual(back[0], width - 1, delta=1.5)
        self.assertAlmostEqual(back[1], height - 1, delta=1.5)

    def test_reversed_order_is_rejected(self):
        points = [(0, 200), (0, 20), (300, 20), (300, 200)]
        result = calibrate(points, (320, 240))
        self.assertFalse(result["ok"])
        self.assertIn("顺序", result["message"])

    def test_crossed_points_are_rejected(self):
        result = calibrate([(10, 10), (200, 180), (20, 180), (190, 10)], (320, 240))
        self.assertFalse(result["ok"])

    def test_far_baseline_longer_is_not_reliable(self):
        points = [(200, 300), (220, 300), (400, 20), (20, 20)]
        result = calibrate(points, (420, 340))
        self.assertTrue(result["ok"], result["message"])
        self.assertFalse(result["reliable"])
        self.assertTrue(result["warnings"])

    def test_zones_and_valid_region(self):
        self.assertEqual(zone_of(4, 1), "底线")
        self.assertEqual(zone_of(4, -1), "底线")
        self.assertEqual(zone_of(4, 8), "中场")
        self.assertEqual(zone_of(4, 11), "网前")
        self.assertEqual(zone_of(4, 20), "底线")
        self.assertEqual(side_of(1), "左")
        self.assertEqual(side_of(4.115), "中路")
        self.assertEqual(side_of(7), "右")
        self.assertTrue(in_valid_region(4, -3))
        self.assertFalse(in_valid_region(4, -5))
        self.assertFalse(in_valid_region(12, 1))


if __name__ == "__main__":
    unittest.main()
