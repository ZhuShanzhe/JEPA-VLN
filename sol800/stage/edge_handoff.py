"""Allow a single measured step into the local controller's operating range."""
import math
import numpy as np
from metric_instance_geometry import camera_coordinates, camera_matrix
from observed_report import FORWARD_M, FORWARD_LIMIT_DEG, REVIEW_DEPTH_M

LOCAL_RANGE_M = 4.0

def can_enter_local_range(agent, obs, info):
    ready, source, cid, view, reason = info
    yaw, tilt, horizontal, _, _ = view
    if (ready or not np.isfinite(view).all() or not 0 <= int(obs.step_count) - source <= 3
            or abs(yaw)>FORWARD_LIMIT_DEG or abs(tilt)>25
            or not LOCAL_RANGE_M < horizontal <= LOCAL_RANGE_M+FORWARD_M
            or agent._leg_ready() or agent._probe_ready()):
        return False
    nxt=math.sqrt(horizontal**2 + FORWARD_M**2 -
                  2*horizontal*FORWARD_M*math.cos(math.radians(yaw)))
    if nxt > LOCAL_RANGE_M or math.ceil((horizontal-REVIEW_DEPTH_M)/FORWARD_M)+1 > obs.max_steps-obs.step_count:
        return False
    # Use only the current registered ray with contemporaneous, consistent depth.
    frame = agent._metric_instance_camera.frames.get(int(obs.step_count))
    anchor = agent._metric_instance_anchors.get(cid)
    if (frame is None or anchor is None or frame.component != anchor.component
            or anchor.source_step != source or frame.bundle.step != int(obs.step_count)):
        return False
    ray = camera_coordinates(frame.pose,anchor.point)
    if not np.isfinite(ray).all() or ray[2] <= 0:
        return False
    x,y = (camera_matrix(frame.bundle.hfov) @ ray)[:2]/ray[2]
    depth=frame.bundle.metric_depth()
    h,w=depth.shape
    if not (14 < x < w-14 and 14 < y < h-14):
        return False
    patch=depth[int(y)-13:int(y)+14,int(x)-13:int(x)+14]
    if np.count_nonzero(np.isfinite(patch) & (np.abs(patch-ray[2]) < .16)) < 18:
        return False
    return agent._clearance(obs,0)=='clear' and agent._foot(0)=='clear'
