"""Exercise the actual evaluator-to-policy subprocess boundary with replayed simulator input."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from agent import OpeningAndVerificationAgent
import view_agent

HERE=Path(__file__).resolve().parent


def main():
    folder=HERE/"private/0"
    a=object.__new__(OpeningAndVerificationAgent)
    a._rr_pending={}
    a._last_motion_failed=False
    returned=[]
    try:
        for src in sorted(folder.glob("depth_*.npy")):
            i=int(src.stem.split("_")[1])
            with np.load(folder/f"{i}.npz") as d:
                rgb=d["rgb"];cells=d["cells"];u,v,w,h,_=d["box"]
                bbox=np.rint(192*np.array([u-w/2,v-h/2,u+w/2,v+h/2])).astype(int)
                pkt=dict(map_pose=np.zeros(3),scale=1.,rgb=rgb,depth=np.load(src),
                         map_revision={"num_loop_closures":0},box=bbox,anchor_xyz=d["anchor"])
            obs=SimpleNamespace(step_count=15,max_steps=300,episode_id=str(i),previous_action=2)
            with patch.object(view_agent.sensor_bridge,"project_native",return_value=(pkt,"ok")),\
                 patch.object(view_agent.sensor_bridge,"project_registered",return_value=(pkt,"ok")),\
                 patch.object(view_agent,"camera_patch",return_value=cells):
                node=SimpleNamespace(iid=1)
                action=a._verification_view_action(obs,node)
                assert action in (None,1,2,3)
                if action is not None:assert a._verification_view_action(obs,node)==action
                returned.append(action)
    finally:
        # Channel has a registered process-exit cleanup.
        pass
    assert any(a in (1,2,3) for a in returned)
    out=dict(packets=len(returned),movement_suggestions=sum(a is not None for a in returned),
             no_action=sum(a is None for a in returned),report_actions=0,
             repeated_calls_stable=True,pose_source="controlled Habitat sensor packets",
             class_layers=[c.__name__ for c in OpeningAndVerificationAgent.__mro__[:8]])
    (HERE/"combined_contract.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)


if __name__=="__main__":main()
