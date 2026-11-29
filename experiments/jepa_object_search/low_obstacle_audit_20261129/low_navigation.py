"""Connect the MOST exploration callback, local JEPA planner and the host's camera actuator."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "low_memory_20261129"), str(ROOT / "low_route_v2_20261129")]

from low_inspection import FORWARD, LEFT, RIGHT, LOOK_DOWN, LEVEL, PITCH_DEG, load_low_inspection
from most_low_memory import MostLowExplorer


class LowNavigation:
    """Use one instance per host navigation stream. All interfaces return synchronized frame pairs."""

    def __init__(self, device="cpu", mode="cached_pitch"):
        self.memory = MostLowExplorer()
        self.controller = load_low_inspection(mode=mode, device=device)
        self.inspection = self.memory.bind_inspection(self.controller)
        self.needs_tilt = mode in {"cached_pitch", "cost_aware", "no_cache_pitch"}

    def on_exploration(self, agent, observation, metric_frame, *, floor=0, epoch=0):
        return self.memory.record_exploration(agent, observation, metric_frame,
                                              floor=floor, epoch=epoch)

    def inspect(self, agent, observe, move_base, move_camera, box, forward_steps, budget,
                directory, *, floor=0, epoch=0):
        """move_base accepts forward/left/right. move_camera accepts absolute degrees from level.

        Each actuator returns (native_observation, metric_frame) after a single budgeted step.
        The callbacks are separate because the original task may assign different meanings to
        integer action IDs 4 and 5. Hosts without pitch may explicitly select passive mode.
        """
        if self.needs_tilt and not callable(move_camera):
            raise ValueError("active low inspection requires an independent calibrated pitch action")

        def move(action):
            if action in (FORWARD, LEFT, RIGHT):
                return move_base(action)
            if self.needs_tilt and action in (LOOK_DOWN, LEVEL):
                return move_camera(PITCH_DEG if action == LOOK_DOWN else 0.)
            raise ValueError(f"unsupported local action {action}")

        return self.inspection.run(agent, observe, move, box, forward_steps, budget, directory,
                                   floor=floor, epoch=epoch)
