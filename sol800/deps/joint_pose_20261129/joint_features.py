"""Shared route representation for zero-translation and translating observation actions."""
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"layout_detour_20261129"))
from layout_model import describe
from layout_paths import axes,path


def describe_joint(plan,patch,xy,yaw,goal_local,box):
    plan=tuple(plan)
    if not plan or any(a not in (1,2,3) for a in plan):
        raise ValueError("expected forward, left and right actions")
    xy=np.asarray(xy)
    goal_local=np.asarray(goal_local)
    heading=(plan.count(2)-plan.count(3))*math.pi/6
    pts=path(plan)
    if len(pts):
        old=describe(plan,patch,xy,yaw,goal_local,box)
        end=pts[-1]
    else:
        end=np.zeros(2)
        side,depth=goal_local[[0,2]]@axes(heading).T
        z=max(.15,depth)
        est=box[2]*box[3]*(box[4]/z)**2
        geo=np.r_[end,side/z,goal_local[1]/z,depth,math.sin(heading),math.cos(heading),
                  math.log(max(1.e-5,est)/.01)]
        to_target=goal_local[[0,2]]@axes(yaw)
        ray=xy+np.arange(1,10)[:,None]/10*to_target
        cells=patch.query(ray[:,0],ray[:,1])
        old=np.r_[np.clip(geo,-15,15),0.,0.,0.,np.mean(cells==0),np.mean(cells==2),
                  np.linalg.norm(to_target),len(plan)/30,0.]
    vec=goal_local[[0,2]]-end
    relative=math.atan2(-vec[0],vec[1])-heading
    start_distance=np.linalg.norm(goal_local[[0,2]])
    distance=np.linalg.norm(vec)
    # Explicitly represent terminal orientation error, remaining range, progress and route type.
    extra=[math.sin(relative),math.cos(relative),min(distance/5,3.),(start_distance-distance)/5,
           end[0]/3,end[1]/3,plan.count(1)==0,(len(plan)-plan.count(1))/12]
    result=np.r_[old,extra].astype(np.float32)
    assert result.shape==(24,) and np.isfinite(result).all()
    return result
