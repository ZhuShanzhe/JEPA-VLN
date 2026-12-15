"""MOST-Nav adapter. Only a validated exploration target may change."""
from dataclasses import dataclass
import copy
import math
import numpy as np


@dataclass(frozen=True)
class Visible:
    rgb: np.ndarray
    goal_text: str
    target_count: int
    step_count: int
    previous_action: object
    max_steps: int = 800
    target_mode: str = "many"
    goal_type: str = "description"
    episode_id: str = "local"


class Episode:
    """Copy fields by positive selection. Keep a single text goal across actions."""
    def __init__(self):
        self.instruction = None
        self.previous = None
        self.steps = 0

    def take(self, raw):
        if raw.step_count != self.steps or not 0 <= self.steps < 800 or raw.max_steps != 800:
            raise ValueError("Unexpected action counter or budget")
        if raw.previous_action != self.previous:
            raise ValueError("Action stream not synchronized")
        if self.instruction is None:
            if (raw.target_mode != "many" or raw.goal_type == "image" or not raw.goal_text
                    or raw.target_count is None or int(raw.target_count) < 1):
                raise ValueError("Expected a text ManyON instruction")
            self.instruction = (str(raw.goal_text), int(raw.target_count))
        image = np.asarray(raw.rgb)
        if image.ndim != 3 or image.shape[-1] not in (3, 4) or image.dtype != np.uint8:
            raise ValueError("Expected an RGB camera image")
        return Visible(image[:, :, :3].copy(), *self.instruction, self.steps, self.previous)

    def commit(self, action):
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)) or action not in range(1, 7):
            raise ValueError("Invalid ManyON primitive")
        self.previous = int(action)
        self.steps += 1
        return self.previous


def local_grid(grid, pose, scale):
    """Resample MOST's estimated BEV in the training camera's right/forward frame."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    right, fwd = np.meshgrid(np.arange(-64, 65) * .125, np.arange(-64, 65) * .125)
    dx = x + (c * fwd + s * right) / scale
    dy = y + (s * fwd - c * right) / scale
    i = np.floor((dx - grid.origin[0]) / grid.res).astype(np.int64)
    j = np.floor((dy - grid.origin[1]) / grid.res).astype(np.int64)
    h, w = grid.free.shape
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    cells = np.zeros(i.shape, np.uint8)
    ij = (j[ok], i[ok])
    cells[ok] = np.where(grid.obstacle[ij], 2, grid.free[ij].astype(np.uint8))
    return cells


def forecast(path, pose, scale, reach, budget):
    # Simulate only the published action kinematics on a private follower copy.
    from agents.navigator import PathFollower
    f = PathFollower(scale=scale, reach_m=reach)
    f.set_path(list(path))
    f.x, f.y, f.yaw = pose
    seq = []
    for _ in range(min(28, budget)):
        a, done = f.next_action()
        if done or a is None:
            break
        if a not in (1, 2, 3):
            raise ValueError("Unknown follower action")
        f.dead_reckon(a)
        seq.append(int(a))
    return tuple(seq)


def rank(host, obs, result, scorer, arm):
    if arm not in ("off", "shadow", "direct", "jepa"):
        raise ValueError("Unknown experiment")
    if arm == "off" or result.action != "GOTO_FRONTIER" or result.validation != "ok":
        return result, None
    clusters = host._last_frontier_clusters
    if len(clusters) < 2:
        return result, {"bypass": "no_alternative"}
    ids = ["f%d" % i for i in range(len(clusters))]
    if result.target_id not in ids:
        return result, {"bypass": "invalid_choice"}
    grid, pose, scale = host._frontier_grid, host._frontier_pose, host._frontier_scale
    if pose is None:
        pose = host._frontier_slam_pose
    if (grid is None or pose is None or scale is None or scale <= 0 or
            not np.isfinite([*pose, *grid.origin, scale, grid.res]).all() or grid.res <= 0):
        return result, {"bypass": "no_stable_snapshot"}
    if getattr(host, "_last_frontier_step", -1) != obs.step_count:
        return result, {"bypass": "stale_snapshot"}
    plans = {}
    for fid, row in zip(ids, clusters):
        path = row.get("path")
        if (path is None or len(path) < 2 or row.get("scale") is None
                or not math.isclose(float(row["scale"]), scale)
                or not all(np.isfinite(point[:2]).all() for point in path)):
            continue
        plan = forecast(path, pose, scale, host.reach_m, obs.max_steps - obs.step_count)
        if 1 in plan:
            plans[fid] = plan
    if result.target_id not in plans or len(set(plans.values())) < 2:
        return result, {"bypass": "no_distinct_motion"}
    # Never pass the observation, raw scene identifiers, controller or simulator.
    scores = scorer(obs.rgb.copy(), local_grid(grid, pose, scale), tuple(plans.values()))
    if len(scores) != len(plans) or not all(math.isfinite(float(s)) for s in scores):
        raise ValueError("Invalid route scores")
    values = dict(zip(plans, map(float, scores)))
    best = max(values.values())
    winners = [k for k, v in values.items() if v == best]
    proposed = winners[0] if len(winners) == 1 else result.target_id
    selected = copy.copy(result)
    if arm != "shadow":
        selected.target_id = proposed
    return selected, {"original": result.target_id, "suggested": proposed,
                      "sent": selected.target_id, "scores": values, "plans": plans}


class RouteOnly:
    """Mixin before the original NavAgent. The upstream checkout stays untouched."""
    arm = "off"
    scorer = None

    def reset(self):
        self.visible = Episode()
        return super().reset()

    def act(self, observation):
        if not hasattr(self, "visible"):
            self.visible = Episode()
        if not self.pose_free or self.scale_source != "ruler" or self.oracle_geometry:
            raise RuntimeError("RGB-only invariant violated")
        self._current = self.visible.take(observation)
        self._route_error = None
        try:
            action = super().act(self._current)
            if self._route_error:
                raise RuntimeError("Ranking failed. Do not score this episode") from self._route_error
            return self.visible.commit(action)
        finally:
            self._current = None

    def bind(self, arm, scorer, record):
        # Change the validated choice BEFORE the host records the destination.
        # The original decision trace stays available for paired checks.
        self.arm, self.scorer = arm, scorer
        if arm == "off":
            return
        decide = self.decision_loop.decide

        def select(event, world_state, *args, **kwargs):
            # Frontier IDs are positional. A refresh can reuse an ID for a new path.
            before = self._last_frontier_clusters
            grid = self._frontier_grid
            result = decide(event, world_state, *args, **kwargs)
            if result is None or result.action != "GOTO_FRONTIER":
                return result
            try:
                rows = world_state.get("frontiers", [])
                expected = ["f%d" % i for i in range(len(self._last_frontier_clusters))]
                if (before is not self._last_frontier_clusters or grid is not self._frontier_grid
                        or [r["id"] for r in rows] != expected):
                    record(dict(step=self._current.step_count, bypass="changed_menu"))
                    return result
                choice, entry = rank(self, self._current, result, scorer, arm)
                if entry is not None:
                    record(dict(entry, step=self._current.step_count))
                return choice
            except Exception as exc:
                # The native client can catch decision exceptions and fall back.
                # Surface technical failures outside that layer before env.step.
                self._route_error = exc
                raise
        self.decision_loop.decide = select
