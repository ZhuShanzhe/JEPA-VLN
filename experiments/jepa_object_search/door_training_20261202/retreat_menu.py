"""Discrete observation moves with a native collision-checked retreat option."""
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"layout_detour_20261129"))
from layout_paths import axes,path,turns

TURN=math.pi/6


def terminal(plan):
    walked=path(plan)
    endpoint=walked[-1] if len(walked) else np.zeros(2)
    return endpoint, (plan.count(2)-plan.count(3))*TURN


def menu(anchor,budget=17):
    """Back up by turning, taking normal forward steps and facing the target again."""
    candidates={(2,),(3,),(2,2),(3,3)}
    for heading in (-6,-5,-4,-3,0,3,4,5):
        for steps in (1,2,3,4):
            leg=turns(heading)+(1,)*steps
            (x,z),_=terminal(leg)
            facing=math.atan2(x-anchor[0],anchor[2]-z)
            aim=round(facing/TURN)
            candidates.add(leg+turns(aim-heading))
    return sorted((p for p in candidates if len(p)<=budget),key=lambda p:(len(p),p))


def utility(prob,plans):
    return prob[:,3] + .15*prob[:,1] - .006*np.array([len(p) for p in plans])
