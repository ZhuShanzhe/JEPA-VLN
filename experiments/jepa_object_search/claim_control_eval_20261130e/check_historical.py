"""Exercise both candidate rankers at a real archived registered cue and current pose, with identical safety checks."""
import json
import sys
import numpy as np
from protocol import HERE,ROOT,HM,digest,write_once

sys.path.insert(0,str(HM))
from worker import Worker,relative,VerificationRanker
from layout_memory import LayoutMap


def main():
    frames=ROOT/"most_live_revisit/private_preflight"
    with np.load(frames/"source.npz") as data:ref={k:data[k] for k in ("rgb","depth","anchor_xyz","map_pose","scale","box")}
    with np.load(frames/"current.npz") as data:now={k:data[k] for k in ("rgb","depth","map_pose","scale")}
    x,z,h=relative(ref["map_pose"],now["map_pose"],float(now["scale"]))
    cells=LayoutMap.from_depth_history([dict(x=x,z=z,yaw=h,depth=ref["depth"]),dict(x=0.,z=0.,yaw=0.,depth=now["depth"])],episode="same_observations").cells
    packet=dict(now,cells=cells,ref_pose=ref["map_pose"],ref_scale=ref["scale"],ref_depth=ref["depth"],ref_rgb=ref["rgb"],ref_anchor_xyz=ref["anchor_xyz"])
    meta=dict(token="archived_singleton",ref_box=ref["box"].tolist(),step=159,remaining=6,epoch=0,previous=1,bump=False)
    out={}
    for model in ("jepa","direct"):
        actor=Worker()
        if model=="direct":actor.ranker=VerificationRanker(ROOT/"verification_view_20261130c/private_direct.pt")
        response=actor.query(packet,meta)
        out[model]={k:response.get(k) for k in ("action","reason")}
    write_once(HERE/"historical_pair.json",dict(arms=out,registered_pair=1,source_sha=digest(frames/"source.npz"),
               current_sha=digest(frames/"current.npz"),motion_budget=6,outcome="action availability only",paid_calls=0))
    print(json.dumps(out))


if __name__=="__main__":main()
