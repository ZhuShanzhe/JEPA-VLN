"""Choose a safe retreat with the fine-tuned verification model."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("door_disambiguation_20261202","verify_pose_transfer_20261130c")]
from pair_view_worker import OccupancyPatch, LowMap, SWEEP, describe_candidate, encode_current, supported_footprints, visual_input
from scoring import FrozenImageEncoder
from verification_ranker import VerificationRanker
from retreat_menu import menu,terminal,utility


def choose_retreat(encoder,ranker,packet,meta):
    a=np.asarray(packet["anchors"][0],float)
    cells=packet["cells"]
    patch=OccupancyPatch(0.,0.,"white-door",0,0)
    patch.cells[:]=cells
    low=LowMap()
    low.observe(packet["depth"],(0.,0.,0.),step=int(meta["step"]))
    front_clear=(np.all(patch.query(SWEEP[:,0],SWEEP[:,1])==1) and low.sweep(0.,0.,0.)["state"]!="blocked")
    if meta.get("resume"):
        plan=tuple(meta["resume"])
        good=(len(plan)<=meta["remaining"] and supported_footprints([plan],cells)[0]
              and (plan[0]!=1 or front_clear))
        return dict(actions=list(plan) if good else [],reason="retreat_resume" if good else "retreat_prefix_blocked")
    start=np.linalg.norm(a[[0,2]])
    candidates=[p for p in menu(a,int(meta["remaining"])) if
                np.linalg.norm(a[[0,2]]-terminal(p)[0])>start+.16 and terminal(p)[0][1]<-.08]
    if not candidates:
        return dict(actions=[],reason="retreat_budget_no_candidate")
    allowed=supported_footprints(candidates,cells)
    plans=[p for p,ok in zip(candidates,allowed) if ok and (p[0]!=1 or front_clear)]
    if not plans:
        # Explicitly record how many motions the unmodified navigation safety gate rejected.
        return dict(actions=[],reason="retreat_unobserved_or_blocked",candidates=len(candidates),admitted=0)
    box=packet["boxes"][0]
    inp=encode_current(encoder.encode([visual_input(packet["rgb"]),visual_input(packet["crop_0"])]).ravel(),a,box)
    features=np.stack([describe_candidate(p,patch,np.zeros(2),0.,a,box) for p in plans])
    scores=ranker.score(inp,features)
    values=np.column_stack([scores[key] for key in ("reach","clear","near","joint")])
    sel=int(np.argmax(utility(values,plans)))
    return dict(actions=list(plans[sel]),reason="learned_retreat",candidates=len(candidates),admitted=len(plans))


if __name__=="__main__":
    encoder=FrozenImageEncoder()
    ranker=VerificationRanker(HERE/"retreat_jepa.pt")
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        message=json.loads(line)
        with np.load(message["path"]) as data:
            result=choose_retreat(encoder,ranker,data,message["meta"])
        print("LIVE_RESULT "+json.dumps(result),flush=True)
