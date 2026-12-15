"""Rank shared safe views with the existing frozen same-instance JEPA head."""
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"persistent_revisit_20261201"))
from view_worker import frozen,pose_candidates,shortest_options,supported_footprints,describe_candidate
from view_worker import OccupancyPatch,encode_current,path,visual_input
from low_memory import LowMap,SWEEP


def pair_view_score(plans,anchors,utilities):
    result=[]
    for plan,u in zip(plans,utilities):
        ends=path(plan)
        x,z=ends[-1] if len(ends) else (0.,0.)
        heading=(plan.count(2)-plan.count(3))*math.pi/6
        angles=np.array([math.atan2(-(ax-x),az-z)-heading for ax,_,az in anchors])
        angles=np.arctan2(np.sin(angles),np.cos(angles))
        margin=float(np.max(np.abs(angles)))
        sep=abs(math.remainder(angles[1]-angles[0],math.tau)) if len(anchors)==2 else 0.
        # A predicted useful view should show each leaf away from a crop boundary.
        framing=.30*max(0,1-margin/(math.pi/4))+.20*min(sep/.28,1.)-max(0,margin-math.pi/4)
        movement=.08*min(math.hypot(x,z)/.5,1.)
        result.append(float(np.min(u)+.25*np.mean(u)+framing+movement-.018*len(plan)))
    return result


def shows_pair(plan,anchors):
    ends=path(plan)
    x,z=ends[-1] if len(ends) else (0.,0.)
    heading=(plan.count(2)-plan.count(3))*math.pi/6
    angles=[abs(math.remainder(math.atan2(-(a-x),c-z)-heading,math.tau)) for a,_,c in anchors]
    return max(angles)<math.radians(41)


def query(worker,p,m):
    cells=p["cells"]
    anchors=p["anchors"]
    patch=OccupancyPatch(0.,0.,"doors",0,0)
    patch.cells[:]=cells
    low=LowMap()
    low.observe(p["depth"],(0.,0.,0.),step=int(m["step"]))
    allowed_forward=bool(np.all(patch.query(SWEEP[:,0],SWEEP[:,1])==1) and low.sweep(0.,0.,0.)["state"]!="blocked")
    if m.get("resume"):
        plan=tuple(m["resume"])
        safe=(len(plan)<=m["remaining"] and supported_footprints([plan],cells)[0]
              and (plan[0]!=1 or allowed_forward))
        return dict(actions=plan if safe else [],reason="resumed_clearance" if safe else "resume_clearance_failed")
    plans=sorted({plan for anchor in anchors for plan in pose_candidates(anchor,m["remaining"])},key=lambda p:(len(p),p))
    if not plans:
        return dict(actions=[],reason="no_candidates")
    allowed=supported_footprints(plans,cells)
    allowed &= np.array([plan[0]!=1 or allowed_forward for plan in plans])
    admitted=shortest_options(plans,allowed)
    plans=[plan for plan,ok in zip(plans,admitted) if ok]
    if not plans:
        return dict(actions=[],reason="no_safe_candidate")
    framed=[plan for plan in plans if len(anchors)==2 and shows_pair(plan,anchors)]
    if framed:
        plans=framed
    vectors=[]
    for i,(anchor,box) in enumerate(zip(anchors,p["boxes"])):
        context=encode_current(worker.encoder.encode([visual_input(p["rgb"]),visual_input(p[f"crop_{i}"])]).ravel(),anchor,box)
        candidates=np.stack([describe_candidate(plan,patch,np.zeros(2),0.,anchor,box) for plan in plans])
        utility=np.asarray(worker.ranker.score(context,candidates)["utility"],float).reshape(-1)
        if not np.isfinite(utility).all() or len(utility)!=len(plans):
            raise ValueError("invalid frozen JEPA output")
        vectors.append(utility)
    scores=pair_view_score(plans,anchors,np.array(vectors).T)
    return dict(actions=plans[int(np.argmax(scores))],reason="joint_jepa_view",candidates=len(plans),anchors=len(anchors))


if __name__=="__main__":
    worker=frozen.Worker()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        job=json.loads(line)
        with np.load(job["path"]) as packet:
            reply=query(worker,packet,job["meta"])
        print("LIVE_RESULT "+json.dumps(reply),flush=True)
