"""A fresh independent source can resolve these advisory doubts. One source is never proof of identity."""
import math
import numpy as np


def capture(decision):
    if not decision:return None
    ws=decision.get("world_state",{})
    state=decision.get("agent_snapshot",{})
    pose=ws.get("navigation",{}).get("current_pose") or {}
    metric=state.get("metric_transform") or {}
    anchor=state.get("slam_anchor")
    try:
        scale=float(metric["scale"])
        raw=np.array([pose["x_m"],pose["y_m"]],float)/scale
        yaw=float(pose["yaw_deg"])
        if scale<=0 or anchor is None or not np.isfinite([*raw,yaw,scale]).all():return None
    except (KeyError,TypeError,ValueError,ZeroDivisionError):return None
    return dict(xy=raw,scale=scale,yaw=yaw,anchor=tuple(anchor))


def reason(records,sources,decision,prior_reports,iid):
    if len(records)!=1:return None
    o=records[0]
    if not o or o.get("bbox") is None or o.get("frame_id") is None:return None
    box=np.asarray(o["bbox"],float)
    if box.shape!=(4,) or not np.isfinite(box).all():return None
    size=box[2:]-box[:2]
    if min(size)<=0:return None
    lower=box[:2]<=2
    upper=box[2:]>=516
    if sources and int(lower.sum()+upper.sum())>=1 and max(size)/min(size)>=3:
        sem=sources[0].semantic
        if sem is not None and sem["minimum_margin"]>=.025:
            return "clipped_narrow_single_source_class_doubt"
    if not any(lower&upper) or decision is None:return None
    pose=capture(decision)
    if pose is None:return None
    w=decision["world_state"]
    candidate=next((x for x in w.get("instances",[]) if x.get("id")==iid),{})
    neighbors={x["id"] for x in candidate.get("nearby",[]) if x.get("reported") and x.get("dist_m",99)<=2.0}
    ambiguous_frame=any(abs(int(r["frame_id"])-int(o["frame_id"]))<=1 and
                  int(r["step"])==int(o["step"]) for r in w.get("rejected_spots",[]))
    if not (neighbors and ambiguous_frame):return None
    for old,old_pose in prior_reports:
        if old not in neighbors or old_pose is None or pose["anchor"]!=old_pose["anchor"]:continue
        delta=np.linalg.norm(pose["xy"]-old_pose["xy"])*pose["scale"]
        angle=abs(math.remainder(old_pose["yaw"]-pose["yaw"],360))
        if delta<=.75 and 15<=angle<=150:
            return "previous_site_changed_heading_with_ambiguous_source"
    return None
