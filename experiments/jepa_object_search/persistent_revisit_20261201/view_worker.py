"""Run the frozen same-instance JEPA head over a larger, collision-checked pose menu."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify_pose_transfer_20261130c"))
import worker as frozen
from scoring import supported_footprints
from detour_ranker import describe_candidate
from layout_memory import OccupancyPatch
from layout_model import encode_current
from layout_paths import path, proposals, turns
from pose_menu import menu
from prior_cues_score import visual_input

legacy_features=frozen.features

def pose_candidates(anchor, budget):
    turns_only = [turns(k) for k in (-1, 1, -2, 2)]
    bends = [actions for actions, _, bend in proposals(anchor, budget) if bend]
    unique = sorted(set(turns_only + menu(anchor) + bends), key=lambda p: (len(p),p))
    return [p for p in unique if len(p) <= budget]


def shortest_options(plans, admitted):
    """One shortest safe route per terminal position and camera heading."""
    seen = set()
    keep = np.zeros(len(plans), dtype=bool)
    for i, (plan, safe) in enumerate(zip(plans, admitted)):
        if not safe:
            continue
        points = path(plan)
        endpoint = points[-1] if len(points) else (0.,0.)
        pose = (*np.round(endpoint,2), (plan.count(2)-plan.count(3)) % 12)
        if pose not in seen:
            seen.add(pose)
            keep[i] = True
    return keep


def features(rgb,crop,box,anchor,cells,encoder,*,budget,recovery):
    if not recovery:
        legacy=legacy_features(rgb,crop,box,anchor,cells,encoder)
        if any(ok and len(plan)<=budget for plan,ok in zip(legacy[2],legacy[3])):
            return legacy
        context=legacy[0]
    else:
        context=encode_current(encoder.encode([visual_input(rgb),visual_input(crop)]).ravel(),anchor,box)
    patch=OccupancyPatch(0,0,"verification",0,0)
    patch.cells[:]=cells
    plans=pose_candidates(anchor,max(1,min(14,budget)))
    values=np.stack([describe_candidate(plan,patch,np.zeros(2),0.,anchor,box) for plan in plans])
    # A turn needs no forward clearance. Every translating plan must pass all sampled footprints.
    allowed=shortest_options(plans,supported_footprints(plans,cells))
    return context,values,plans,allowed


if __name__=="__main__":
    worker=frozen.Worker()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        job=json.loads(line)
        meta=job["meta"]
        def current_features(*args):
            return features(*args,budget=meta["remaining"],recovery=bool(meta.get("recover")))
        frozen.features=current_features
        with np.load(job["path"]) as packet:
            reply=worker.query(packet,meta)
        print("LIVE_RESULT "+json.dumps(reply),flush=True)
