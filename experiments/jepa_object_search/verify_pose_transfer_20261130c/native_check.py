"""Use RGB, estimated depth and the saved metric frame of an actual registered MOST instance."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"layout_map_bridge_20261129"))
from layout_memory import LayoutMap
from worker import Worker,relative


def main():
    source=HERE.parent/"most_live_revisit/private_preflight"
    with np.load(source/"source.npz") as f: ref=dict(f)
    with np.load(source/"current.npz") as f: now=dict(f)
    x,z,h=relative(ref["map_pose"],now["map_pose"],float(now["scale"]))
    cells=LayoutMap.from_depth_history([dict(x=x,z=z,yaw=h,depth=ref["depth"]),
                                        dict(x=0.,z=0.,yaw=0.,depth=now["depth"])],episode="archive").cells
    meta=dict(token="two_frame_input",ref_box=ref["box"].tolist(),step=159,remaining=14,
              epoch=0,previous=1,bump=False)
    p=dict(now,cells=cells,ref_pose=ref["map_pose"],ref_scale=ref["scale"],ref_depth=ref["depth"],
           ref_rgb=ref["rgb"],ref_anchor_xyz=ref["anchor_xyz"])
    actor=Worker()
    r=actor.query(p,meta)
    assert r.get("action") in (None,1,2,3)
    empty=actor.query(p,dict(meta,remaining=0,token="empty_budget"))
    assert empty.get("action") is None
    out=dict(real_pair=r,budget_zero=empty,paid_calls=0)
    (HERE/"native_check.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":main()
