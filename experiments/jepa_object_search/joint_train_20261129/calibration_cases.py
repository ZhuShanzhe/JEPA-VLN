"""Audit how the calibrated model trades turning and translating on the same candidate set."""
from collections import Counter
import json
import os
from unittest.mock import patch
import numpy as np
import torch
from train_joint import HERE, ROOT, old, describe_joint, JointRanker
from layout_paths import path
from layout_model import learned_net


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    houses=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]["val"]
    with patch.object(old,"HERE",HERE),patch.object(old,"describe",describe_joint):
        (x,y,_),_,_=old.prepare("val",houses,old.FrozenImageEncoder(ROOT))
    old_weights=torch.load(ROOT/"layout_detour_20261129/private_layout.pt",map_location="cpu",weights_only=True)
    oldnet=learned_net(len(old_weights["mu"]))
    oldnet.load_state_dict(old_weights["weights"])
    oldnet.eval()
    new=JointRanker()
    cases={}
    paired=Counter()
    selected=Counter()
    with torch.inference_mode():
        norm=((x[:,:-8]-old_weights["mu"])/old_weights["sd"]).clamp(-6,6)
        prob=oldnet(norm)[1].sigmoid()
        oldscore=(prob[:,0]**2*prob[:,1]).numpy()
    for house in houses:
        folder=HERE/"private_branches"/f"val_{house}"
        rows=json.loads((folder/"done.json").read_text())
        for groupid in sorted({r["group"] for r in rows}):
            branches=[r for r in rows if r["group"]==groupid]
            assert len(branches)==56
            assert all(1 not in r["plan"] and r["reached"] for r in branches[:11])
            for j in range(11,56,3):
                points=[path(tuple(r["plan"]))[-1] for r in branches[j:j+3]]
                assert np.allclose(points,points[0])
                reached=[r["reached"] for r in branches[j:j+3]]
                assert len(set(reached))==1
                h=[(r["plan"].count(2)-r["plan"].count(3))%12 for r in branches[j:j+3]]
                assert len(set(h))==3
    for ids in np.arange(len(y)).reshape(-1,56):
        # The previous 16 layout features occupy the first 16 entries of the new 24-vector.
        allowed=((x[ids,-16]==0)&(x[ids,-15]==0)).numpy()
        clear=(y[ids,1]==1).numpy()
        r=new.score(x[ids[0],:-24].numpy(),x[ids,-24:].numpy())
        j=int(np.argmax(np.where(allowed,r,-np.inf)))
        k=int(np.argmax(np.where(allowed,oldscore[ids],-np.inf)))
        has_yaw=bool((clear[:11]&allowed[:11]).any())
        has_move=bool((clear[11:]&allowed[11:]).any())
        typ=("both" if has_yaw and has_move else "only_yaw" if has_yaw else "only_move" if has_move else "neither")
        c=cases.setdefault(typ,Counter())
        c.update(dict(groups=1,old_clear=bool(clear[k]),new_clear=bool(clear[j]),new_selected_turn=j<11))
        paired[f"{int(clear[k])}_to_{int(clear[j])}"]+=1
        if j>=11:
            selected["move_selected"]+=1
            selected["move_reached"]+=bool(y[ids[j],0])
            selected["move_clear"]+=bool(y[ids[j],1])
    report=dict(calibration_groups=72,by_possible_mapped_endpoint=cases,correct_changes=paired,
                chosen_motion=selected,verified_same_endpoint_triples=len(y)//56*15)
    assert sum(g["groups"] for g in cases.values())==72
    assert sum(g["new_clear"] for g in cases.values())==26
    (HERE/"calibration_cases.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
