"""Synthetic geometry tests for the observation policy. Requires only NumPy."""
import unittest
from types import SimpleNamespace

import numpy as np

from repeated_review import Sighting, footprint, project, rank_views, same_region


class ObservationGeometry(unittest.TestCase):
    def setUp(self):
        self.camera = np.diag([1., -1., -1., 1.])
        self.point = np.array([-.40, -1.15, -1.35])
        self.frame = SimpleNamespace(measured_pose=self.camera, hfov=120.,
                                     depth_mm=np.full((518, 518), 1350, np.uint16))

    def observation(self, step, pose, point=None):
        point = self.point if point is None else point
        image, _ = project(point, pose, 120.)
        box = np.r_[image-[.025, .02], image+[.025, .02]]
        return Sighting(step, step, 0, point, pose, 120., box, str(step))

    def test_source_box_has_measured_angular_extent(self):
        sight = self.observation(1, self.camera)
        area, _ = footprint(sight, self.camera, 120.)
        self.assertAlmostEqual(area, .05*.04)

    def test_detail_and_clearance_before_forward(self):
        sight = self.observation(1, self.camera)
        self.assertIn(1, rank_views(sight, self.frame, clear=True))
        self.assertNotIn(5, rank_views(sight, self.frame, clear=True))
        self.assertNotIn(1, rank_views(sight, self.frame, clear=False))
        self.frame.depth_mm[:] = 650
        self.assertFalse(rank_views(sight, self.frame, clear=True))

    def test_room_context_does_not_merge_neighbouring_surfaces(self):
        previous = self.observation(1, self.camera)
        moved = self.camera.copy()
        moved[0, 3] += .25
        self.assertTrue(same_region(previous, self.observation(3, moved)))
        self.assertFalse(same_region(previous, self.observation(3, moved, self.point+[.4, 0, 0])))
        self.assertFalse(same_region(previous, self.observation(3, self.camera)))


if __name__ == "__main__":
    unittest.main()
