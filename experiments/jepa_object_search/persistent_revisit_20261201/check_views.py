"""Compare the existing and expanded pose menus in the same six-action Habitat fixture."""
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"verify_pose_transfer_20261130c"))
from persistent_agent import InspectionChannel
sys.path.insert(0,str(ROOT/"claim_verification_turn_20261201"))
from paired import OLD, METHOD, play, prior_walk, read, simulator, write_once


class Adapter:
    def __init__(self,blocked=False):
        self.channel=InspectionChannel()
        self.blocked=blocked

    def query(self,obs,cells,pose,ref,meta):
        grid=np.zeros_like(cells) if self.blocked else cells
        return self.channel.infer(dict(rgb=obs["rgb"][:,:,:3],depth=obs["depth"],cells=grid,map_pose=pose,scale=1.,
                                       ref_pose=np.zeros(3),ref_scale=1.,ref_rgb=ref["rgb"],
                                       ref_depth=ref["depth"],ref_anchor_xyz=ref["anchor"]),meta)


def main(house,blocked=False):
    starts=read(METHOD/"private"/str(house)/"starts.json")
    previous=read(ROOT/"claim_verification_turn_20261201"/f"private_{house}.json")
    case=read(ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json")["rows"][house]
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*"+case["scene"]+"*/*.basis.glb")
    goals=read(Path(os.environ["MOST_DATASET_DIR"])/case["scene"]/"goals.json")["goals"]
    views={g["object_id"]:np.array([v["agent_state"]["position"] for v in g["view_points"]],np.float32)
           for g in goals.values()}
    world=simulator(scene)
    agent=world.get_agent(0)
    result=[]
    try:
        adapter=Adapter(blocked=blocked)
        for old in previous:
            k=old["index"]
            src=starts[k]
            key=f"{house}_{k}"
            look=prior_walk(world,agent,np.array(src["pos"]),src["yaw"])
            assert len(look)==old["prior_steps"]
            with np.load(OLD/"private_inputs"/f"hm_{key}.npz") as packet:
                new=play(world,agent,src,look,packet,key,views[src["oid"]],adapter)
            assert new["samples"][0]==old["jepa"]["samples"][0]
            if blocked:
                assert new["actions"][0] in (2,3) and new["reasons"][0]=="verify_pose"
                assert 1 not in new["actions"]
                print(json.dumps(dict(all_forward_blocked=True,
                    selected_rotation_in_simulator=new["actions"][0],
                    six_forward_actions=new["actions"].count(1))))
                return
            result.append(dict(index=k,old=old["jepa"],expanded=new))
    finally:
        if "adapter" in locals():
            adapter.channel.close()
        world.close()
    write_once(HERE/f"private_fallback_views_{house}.json",result)
    print(house,len(result),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main(int(sys.argv[1]),blocked="--blocked" in sys.argv[2:])
