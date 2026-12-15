"""Choose one safe, useful translation before a distant off-axis review.

The input is an already registered observation with aligned metric depth.
No decision here counts as an arrival, semantic match or report.
"""
import math


def next_view(view, pitch_deg, hfov_deg, image_size, forward_m, yaw_limit, review_depth):
    """Project the relative anchor into the next camera at unchanged heading."""
    yaw, _, horizontal, depth, distance = view
    h, w = image_size
    if not all(math.isfinite(v) for v in (*view, pitch_deg, hfov_deg, forward_m)):
        return
    if not (0 < hfov_deg < 180 and w > 0 and h > 0 and forward_m > 0):
        return
    if abs(yaw) <= yaw_limit or horizontal <= review_depth or depth > review_depth:
        return
    # Undo foreshortening at an oblique view. Only a translation changes range.
    heading = math.radians(yaw)
    pitch = math.radians(pitch_deg)
    lateral = horizontal * math.sin(heading)
    ahead = horizontal * math.cos(heading)
    after = math.hypot(ahead - forward_m, lateral)
    axial = depth - forward_m * math.cos(pitch)
    if not (0.30 < axial <= review_depth and horizontal - after >= forward_m / 2):
        return
    # Use the full ray, including the camera mount pitch, to predict crop margin.
    up = distance * math.sin(math.radians(pitch_deg + view[1]))
    down = (ahead - forward_m) * math.sin(pitch) - up * math.cos(pitch)
    focal = w / (2.0 * math.tan(math.radians(hfov_deg / 2.0)))
    pad = min(135, max(64, int(125 / axial)))
    if abs(lateral) * focal / axial + pad >= w / 2 or abs(down) * focal / axial + pad >= h / 2:
        return
    return after


def oblique_only(agent, obs, task, cid, view):
    """Use the normal motion path once, within the original local budget."""
    from observed_report import FORWARD_LIMIT_DEG, FORWARD_M, REVIEW_DEPTH_M

    step = int(obs.step_count)
    if (task.get("range_attempted") or task["used"] >= 14 or task["stale"] >= 5
            or step + 1 >= obs.max_steps or agent._last_motion_failed
            or agent._leg_ready() or agent._probe_ready()):
        return False
    if abs(view[0]) <= FORWARD_LIMIT_DEG or view[2] <= REVIEW_DEPTH_M:
        return False
    frame = agent._metric_instance_camera.frames.get(step)
    if frame is None or frame.bundle.step != step:
        return False
    expected = next_view(view, frame.pitch_deg, frame.bundle.hfov, frame.bundle.rgb.shape[:2],
                         FORWARD_M, FORWARD_LIMIT_DEG, REVIEW_DEPTH_M)
    if expected is None or agent._clearance(obs, 0) != "clear" or agent._foot(0) != "clear":
        return False
    agent._precision_clear = (obs.episode_id, step, agent._obstacle_heading)
    task["range_attempted"] = True
    task["used"] += 1
    task.pop("side_heading", None)
    task.pop("side_pending", None)
    agent._route_log(obs, "intent_action", instance=task["iid"], candidate=cid, action=1,
                     forward_clear=True, reason="oblique_range_correction",
                     before_m=float(view[2]), projected_m=expected, used=task["used"])
    return True


def advance_before_review(agent,obs,task,cid,view):
    from view_margin import choose
    if oblique_only(agent,obs,task,cid,view):
        return True
    return choose(agent,obs,task,cid,view)
