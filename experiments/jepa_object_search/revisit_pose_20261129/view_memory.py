"""Pose affinity for soft repeat suppression on a 25 cm / 30 degree action lattice."""
import numpy as np


class ViewMemory:
    def __init__(self, visits, headings, excluded):
        # A failed translation does not establish which views are possible from its destination.
        # The existing swept-path checks keep that evidence separately.
        attempted = [(p,a) for p,a in excluded if a is not None]
        self.positions = np.asarray(list(visits) + [p for p,_ in attempted])
        self.angles = np.asarray(list(headings) + [a for _,a in attempted])

    def similarity(self, end, yaw):
        distance = np.linalg.norm(self.positions-end, axis=1)
        angle = np.abs(np.arctan2(np.sin(self.angles-yaw),np.cos(self.angles-yaw)))
        # Only identical position-heading pairs (up to odometry noise) are compulsory repeats.
        duplicate = np.any((distance <= .015) & (angle <= np.deg2rad(2)))
        spatial = np.maximum(0.,1.-distance/.25)
        angular = np.maximum(0.,1.-angle/np.deg2rad(30))
        return bool(duplicate), float(np.max(spatial*angular, initial=0.))
