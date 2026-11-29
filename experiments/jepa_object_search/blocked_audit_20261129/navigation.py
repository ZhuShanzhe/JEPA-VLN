"""MOST exploration/inspection host with obstacle-triggered JEPA viewpoint replacement."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "blocked_reroute_20261129"), str(ROOT / "low_obstacle_audit_20261129")]
from low_navigation import LowNavigation
from most_low_memory import MostLowExplorer
from blocked_inspection import load_blocked_inspection


class BlockedNavigation(LowNavigation):
    """Retain the map across requests; incoming and outgoing action contracts match LowNavigation."""
    def __init__(self, device="cpu", ranker=None):
        self.memory = MostLowExplorer()
        self.controller = load_blocked_inspection(device=device, ranker=ranker)
        self.inspection = self.memory.bind_inspection(self.controller)
        self.needs_tilt = True
