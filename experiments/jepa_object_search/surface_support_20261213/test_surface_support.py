"""Small, deterministic contracts for the local geometry fallback. No simulator."""
import unittest
from types import SimpleNamespace
import numpy as np
from surface_support import with_surface_support, sample_support


def read_pixel(frame, xy, box=None, mask=None):
    d = frame.metric_depth()
    x, y = (np.asarray(xy)*[d.shape[1]/1000., d.shape[0]/1000.]).astype(int)
    if (mask is not None and not mask[y, x]) or not np.isfinite(d[y, x]):
        return None
    return np.array([x, y, d[y, x]])


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.d = np.full((100, 100), 2.)
        self.frame = SimpleNamespace(metric_depth=lambda: self.d)
        self.xy = [500., 500.]
        self.m = np.zeros(self.d.shape, bool)
        self.m[20:81, 20:81] = True
        self.m[45:56, 45:56] = False
        self.box = [20, 20, 81, 81]

    def recover(self):
        return with_surface_support(read_pixel)(self.frame, self.xy, self.box, self.m)

    def test_hole_with_occluder(self):
        self.d[45:56, 45:56] = .3
        s = sample_support(read_pixel, self.frame, self.xy, self.box, self.m)
        self.assertTrue(3 <= len(s.pixels) <= 5)
        self.assertEqual(len(s.pixels), len(set(s.pixels)))
        for x, y, z in s.rays:
            self.assertTrue(self.m[int(y), int(x)])
            self.assertEqual(z, 2.)
        np.testing.assert_array_equal(self.recover(), s.rays[0])

    def test_correct_original_only_called_once(self):
        marker = object()
        calls = []
        def original(*args):
            calls.append(True)
            return marker
        self.assertIs(with_surface_support(original)(self.frame, self.xy, self.box, self.m), marker)
        self.assertEqual(len(calls), 1)

    def test_no_region_or_no_box(self):
        fn = with_surface_support(lambda *args: None)
        self.assertIsNone(fn(self.frame, self.xy, self.box))
        self.assertIsNone(fn(self.frame, self.xy, mask=self.m))

    def test_manual_point_not_moved(self):
        self.xy = [530., 510.]
        self.assertIsNone(self.recover())

    def test_invalid_depth_inside_mask(self):
        self.m[45:56, 45:56] = True
        self.d[50, 50] = np.nan
        self.assertIsNone(self.recover())

    def test_wrong_box(self):
        self.box[0] += 1
        self.assertIsNone(self.recover())

    def test_different_sides(self):
        self.d[:, :50] = 4.
        self.assertIsNone(self.recover())

    def test_fragmented(self):
        self.m[:, 45:56] = False
        self.assertIsNone(self.recover())

    def test_thin_hollow_outline(self):
        self.m[25:76, 25:76] = False
        self.assertIsNone(self.recover())

    def test_too_little_depth(self):
        self.d[::2, :] = np.nan
        self.assertIsNone(self.recover())

    def test_unvalidated_points(self):
        fn = with_surface_support(lambda *args: None)
        self.assertIsNone(fn(self.frame, self.xy, self.box, self.m))


if __name__ == '__main__':
    unittest.main()
