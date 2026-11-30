"""Use two archived, registered HM3D RGB observations and the actual frozen CPU worker."""
import json
import math

import numpy as np
from resume_agent import HERE,ROOT,ResumeChannel
from layout_memory import LayoutMap


def main():
    archive=ROOT/"most_live_revisit"
    previous=json.loads((archive/"real_pair_contract.json").read_text())
    with np.load(archive/"private_preflight/source.npz",allow_pickle=False) as f:source=dict(f)
    with np.load(archive/"private_preflight/current.npz",allow_pickle=False) as f:now=dict(f)
    x,y,h=now["map_pose"]
    sx,sy,sh=source["map_pose"]
    dx=(sx-x)*float(now["scale"])
    dy=(sy-y)*float(now["scale"])
    old=dict(x=math.sin(h)*dx-math.cos(h)*dy,z=math.cos(h)*dx+math.sin(h)*dy,
             yaw=sh-h,episode="offline",floor=0,depth=source["depth"])
    current=dict(x=0.,z=0.,yaw=0.,episode="offline",floor=0,depth=now["depth"])
    cells=LayoutMap.from_depth_history([old,current],episode="offline").cells
    packet=dict(now,cells=cells,ref_rgb=source["rgb"],ref_depth=source["depth"],
                ref_pose=source["map_pose"],ref_scale=source["scale"],ref_anchor_xyz=source["anchor_xyz"])
    meta=dict(segment="recorded",step=159,native_action=previous["archived_native_action"],stuck=False,
              bump=previous["archived_received_native_obstruction"],box=None,available=141,
              ref_box=source["box"].tolist())
    channel=ResumeChannel()
    try:
        observed=channel.infer(packet,meta)
        control=channel.infer(packet,dict(meta,segment="obstruction_control",bump=True))
    finally:channel.close()
    assert observed["reason"]==previous["real_choice"] and "action" not in observed
    assert control["scored"] and control["action"]==previous["counterfactual_motion"]
    assert control["family"]==previous["counterfactual_family"]
    assert len(control["remaining_actions"])==control["remaining"] and len(control["goal_map"])==3
    result=dict(archived_native_motion=meta["native_action"],original_state=observed["reason"],
                constructed_obstruction=dict(action=int(control["action"]),family=control["family"],
                remaining=control["remaining"],candidates=control["candidates"],
                public_metric_goal_finite=all(math.isfinite(v) for v in control["goal_map"])),
                grid="observed depth from the two archived images only",
                intermediate_physical_actions_replayed=False,paid_calls=0)
    (HERE/"archived_pair_contract.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
