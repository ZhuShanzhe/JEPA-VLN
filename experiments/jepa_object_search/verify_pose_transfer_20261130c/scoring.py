"""Candidate pose scorers operating solely on the available instance cue and observed map."""
import sys
from pathlib import Path
import numpy as np
from pose_menu import menu

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("verification_view_20261130c","detour_jepa_20261130","pose_horizon_20261128","layout_map_bridge_20261129")]
from detour_ranker import describe_candidate,DetourRanker
from layout_memory import OccupancyPatch
from layout_model import encode_current
from layout_paths import path
from prior_cues_score import visual_input
from long_data import FrozenImageEncoder
sys.path.insert(0,str(ROOT/"low_memory_20261129"))
from low_memory import SWEEP


def supported_footprints(plans,cells):
    patch=OccupancyPatch(0,0,"verify",0,0)
    patch.cells[:]=cells
    preferred=[]
    lateral,forward=SWEEP.T
    for plan in plans:
        x=z=h=0.
        sufficient=True
        for action in plan:
            if action!=1:
                h+=(1 if action==2 else -1)*np.pi/6
                continue
            c,s=np.cos(h),np.sin(h)
            known=patch.query(x+c*lateral-s*forward,z+s*lateral+c*forward)
            if not (known==1).all():
                sufficient=False
                break
            x-=.25*s;z+=.25*c
        preferred.append(sufficient)
    return np.array(preferred)


def features(rgb,crop,box,anchor,cells,encoder):
    current=encode_current(encoder.encode([visual_input(rgb),visual_input(crop)]).ravel(),anchor,box)
    patch=OccupancyPatch(0,0,"verify",0,0)
    patch.cells[:]=cells
    plans=menu(anchor)
    x=np.stack([describe_candidate(p,patch,np.zeros(2),0.,anchor,box) for p in plans])
    allowed=[]
    for p in plans:
        ends=path(p)
        starts=np.vstack((np.zeros(2),ends[:-1]))
        pts=np.vstack((ends,(starts+ends)/2))
        allowed.append(np.all(patch.query(pts[:,0],pts[:,1])==1))
    return current,x,plans,np.array(allowed)
