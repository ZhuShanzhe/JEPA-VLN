"""Rehydrate just the logged commit, then forward all decisions to the frozen selector."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ADAPTER=os.environ.get("RESUME_TEST_ADAPTER","most_resume_20261130")
if ADAPTER not in ("most_resume_20261130","most_resume_align_20261130"):
    raise ValueError("Unknown adapter")
sys.path.insert(0,str(HERE.parent/"most_resume_20261130"))
from resume_worker import ResumeSelector
from live_worker import LowMap


def main():
    torch.set_num_threads(1)
    selector=ResumeSelector()
    from layout_paths import turns
    options=[turns(h) for h in (-1,1,-2,2,-3,3,-4,4,-5,5,6)]
    unique=[plan for plan in options if len(plan)==4 and plan[0]==2]
    assert unique==[(2,2,2,2)]
    print("LIVE_READY",flush=True)
    trial=None
    for row in sys.stdin:
        cmd=json.loads(row)
        meta=cmd["meta"]
        if trial!=meta["trial"]:
            trial=meta["trial"]
            selector.token=meta["segment"]
            actions=meta["rehydrated_actions"]
            goal=meta["close_goal"]
            selector.plan=list(actions[1:])
            selector.commit=(np.array([-goal[1],goal[0]]),goal[2])
            selector.family=meta["rehydrated_family"]
            if selector.family=="pure_turn":assert tuple(actions)==unique[0]
            selector.pool=meta["candidate_count"]
            selector.origin=np.array([0.,0.,0.,1.])
            selector.history=[]
            selector.low=LowMap()
            selector.excluded=[]
            selector.deadline=meta["trial"]+22
            selector.registered_anchor=None
        with np.load(cmd["path"],allow_pickle=False) as packet:
            reply=selector.process(packet,meta)
        # No selection is possible: all decisions must follow or terminate the saved commit.
        assert reply["reason"] in ("continuing_waypoint","completed_waypoint_return_native",
                                   "current_clearance_blocked","current_clearance_unknown","no_admitted_waypoint"),reply
        print("LIVE_RESULT "+json.dumps(reply),flush=True)


if __name__=="__main__":main()
