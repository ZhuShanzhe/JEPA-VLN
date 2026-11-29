"""Deterministic simulation-interface checks for post-obstruction pose and yaw planning."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from blocked_inspection import load_blocked_inspection


def main():
    torch.set_num_threads(1)
    controller=load_blocked_inspection()
    import joint_waypoint as joint
    from joint_features import describe_joint
    from layout_model import describe, encode_current
    from low_inspection import LowInspection
    from check_action_contract import First, Head
    from check_contract import Room
    from observation_actor import box_anchor

    rig=Room()
    frame=rig.frame()
    box=[85,87,107,105]
    xyz, norm_box=box_anchor(box,frame["depth"])
    xy=np.zeros(2)
    patch=joint.local_map([frame],rig.low,{})
    opts=joint.candidates([frame],xyz[[0,2]],12,patch,rig.low,[])
    families=Counter(c.family for c in opts)
    assert set(families)=={"pure_turn","lateral","bent","grid"}, families
    seen=defaultdict(list)
    for c in opts:
        assert len(c.actions)<=12
        feat=describe_joint(c.actions,patch,xy,0.,xyz,norm_box)
        if c.family!="pure_turn":
            assert np.allclose(feat[:16],describe(c.actions,patch,xy,0.,xyz,norm_box))
            for start,end in zip(np.vstack((xy,joint.path(c.actions)[:-1])),joint.path(c.actions)):
                leg=end-start
                assert rig.low.sweep(*start,np.arctan2(-leg[0],leg[1]))["state"]!="blocked"
        seen[tuple(np.round(c.end,4))].append((c,feat))
    same_pos=next(rows for pt,rows in seen.items() if pt!=(0.,0.) and len(rows)>=3)
    c1,f1=same_pos[0]
    c2,f2=next((c,f) for c,f in same_pos[1:] if not np.isclose(np.cos(c.yaw-c1.yaw),1.))
    assert not np.allclose(f1[16:18],f2[16:18])
    current=encode_current(np.zeros(2048,np.float32),xyz,norm_box)
    scores=controller.ranker.score(current,np.stack([f1,f2]))
    assert not np.isclose(scores[0],scores[1],rtol=1e-6,atol=1e-8), scores
    empty=rig.frame()["layout_patch"]
    empty.cells.fill(2)
    pure=joint.candidates([frame],xyz[[0,2]],1,empty,rig.low,[])
    assert all(c.family=="pure_turn" for c in pure) and len(pure)==2
    controller.initial=First([1,1,1,1])
    controller.verifier=Head
    with tempfile.TemporaryDirectory() as folder:
        action_run=controller.run(frame,box,4,18,rig.act,folder)
        assert action_run["actions_used"]==len(rig.actions)<=18
        counts=action_run["low_counts"]
        assert counts["first_recovery_step"]==2
        assert sum(counts.get("joint_"+f+"_selected",0) for f in families)==counts["recovery_waypoints"]
        assert sum(counts.get("joint_"+f+"_reached",0) for f in families)==counts["recovery_reached"]
        old=LowInspection(controller,"cached_pitch")
        a,b=Room(),Room()
        a.low.query=lambda x,z:np.ones_like(np.broadcast_arrays(x,z)[0],np.uint8)
        b.low.query=a.low.query
        old_res=old.run(a.frame(),box,4,6,a.act,folder)
        new_res=controller.run(b.frame(),box,4,6,b.act,folder)
        assert a.actions==b.actions and new_res["status"]==old_res["status"]
    report=dict(template_families=dict(families),same_position_different_heading_changes_score=True,
                translating_features_match_old_16=True,blocked_translation_excluded=True,
                one_step_pure_turns_in_blocked_fixture=len(pure),no_obstruction_actions_equal=True,
                actions_charged=len(rig.actions),action_budget=18,
                selected=counts["recovery_waypoints"],arrived=counts["recovery_reached"])
    (Path(__file__).parent/"contract.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
