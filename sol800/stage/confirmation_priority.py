"""Classify confirmation evidence and route frontiers without task labels."""

import numpy as np


_MAP_EVIDENCE = {
    "snapshot_unavailable": "a current map snapshot with linked frame IDs",
    "source_frame_not_in_snapshot": "the original RGB frame and its matching map entry",
    "source_rgb_or_mask_depth_unavailable": "depth aligned with a clear RGB view and its SAM region",
    "metric_grid_unavailable": "a current traversal grid with known free space",
    "metric_anchor_not_calibrated": "a second RGB-D view with a distinct camera position and consistent metric scale",
    "current_pose_not_bound_to_snapshot": "the current RGB-D frame and camera pose in the same map snapshot",
    "missing_geometry": "RGB, aligned depth, camera pose, and verified scale for the suspicious region",
}


def evidence_needed(reason):
    return _MAP_EVIDENCE.get(reason, "a fresh view that can confirm the same visible instance")


def needs_map_evidence(reason):
    return reason in _MAP_EVIDENCE


def upper_evidence_action(reply, gap, *, live_bound, live_cue, forward_clear):
    """Validate an upper-layer task against evidence already available online."""
    if not isinstance(reply, dict) or not str(reply.get("evidence_reason") or "").strip():
        return None
    action = reply.get("evidence_action")
    if action == "exclude":
        return "exclude" if reply.get("assessment") == "definitely_not_target" else None
    if action == "refresh_map":
        return "refresh_map" if needs_map_evidence(gap) else None
    if action == "parallax":
        return 1 if needs_map_evidence(gap) and live_bound and live_cue and forward_clear else None
    # Orientation/tilt continue to be scored by the existing JEPA view head.
    return None


def _crosses_opening(path, opening, scale):
    points = (np.asarray(path, dtype=float)[:, :2] - opening.center) * scale
    projection = points @ opening.outward
    for before, after, u, v in zip(points[:-1], points[1:], projection[:-1], projection[1:]):
        if (u <= 0 < v or v <= 0 < u) and np.linalg.norm(
                before + (after - before) * (-u / (v - u))) <= opening.width / 2:
            return True
    return False


def frontier_stage(row, openings, scale):
    kind = row.get("reason")
    if kind == "surveyed_opening_approach":
        return "exit_probe"
    if kind == "surveyed_passage":
        return "exit"
    path = row.get("path")
    if path is None or len(path) < 2:
        return "unusable"
    if scale and any(_crosses_opening(path, opening, scale) for opening in openings):
        return "exit"
    if (row.get("geometry_gain") or 0) > 0 or (row.get("semantic_gain") or 0) > 0:
        return "room"
    return "recovery"


def frontier_priority(row):
    return {"room": 0, "exit": 1, "exit_probe": 2, "recovery": 3, "unusable": 4}[
        row["exploration_stage"]]
