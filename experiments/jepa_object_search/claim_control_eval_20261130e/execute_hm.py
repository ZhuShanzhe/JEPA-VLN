"""Evaluate sealed choices in the original simulator. Target IDs and semantic sensors enter only this stage."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import habitat_sim as hs
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis
from protocol import HERE,ROOT,HM,write_once

sys.path.insert(0,str(HM))
from execution import prior_walk,LowMap,SWEEP,LayoutMap,simulator,radius


def execute(sim,ag,source,past,actions,viewpoints):
    if actions is None:return dict(hit=False,strict=False,completed=False,motions=0,status="no_candidate")
    assert 0<len(actions)<=6
    st=hs.AgentState();st.position=np.array(source["pos"]);h=source["yaw"]
    st.rotation=quat_from_angle_axis(h,np.array([0.,1.,0.]));ag.set_state(st)
    obs=sim.get_sensor_observations()
    frames=past.copy();hit=False;strict=False;walked=0;status="completed"
    for i,act in enumerate(actions):
        before=ag.get_state().position.copy()
        frames.append((before,h,obs["depth"].copy()))
        local=[]
        for pos,yaw,depth in frames:
            dx,_,dz=pos-before
            local.append(dict(x=math.cos(h)*dx-math.sin(h)*dz,z=-math.sin(h)*dx-math.cos(h)*dz,yaw=yaw-h,depth=depth))
        patch=LayoutMap.from_depth_history(local,episode="real-prefix")
        low=LowMap();low.observe(obs["depth"],(0.,0.,0.),step=i)
        if act==1 and (not np.all(patch.query(SWEEP[:,0],SWEEP[:,1])==1) or low.sweep(0,0,0)["state"]=="blocked"):
            status="withheld";break
        obs=sim.step({1:"move_forward",2:"turn_left",3:"turn_right"}[act]);walked+=1
        h+=math.pi/6*(int(act==2)-int(act==3))
        current=ag.get_state().position
        if act==1 and np.linalg.norm((current-before)[[0,2]])<.22:
            status="bumped";break
        area=np.count_nonzero(obs["semantic"]==source["oid"])
        if area>=103 and radius(sim.pathfinder,current,viewpoints)<=.25:
            hit=True
            strict |= bool(area>=369)
    return dict(hit=hit,strict=strict,completed=status=="completed",motions=walked,status=status)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("house",type=int,choices=range(5));house=parser.parse_args().house
    pred=HERE/"private_predictions.json"
    assert hashlib.sha256(pred.read_bytes()).hexdigest()==json.loads((HERE/"prediction_hash.json").read_text())["sha256"]
    decisions=json.loads(pred.read_bytes())["hm"]
    folder=HM/"private"/str(house)
    case=json.loads((ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json").read_text())["rows"][house]
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*"+case["scene"]+"*/*.basis.glb")
    goals=json.loads((Path(os.environ["MOST_DATASET_DIR"])/case["scene"]/"goals.json").read_text())["goals"]
    views={g["object_id"]:np.array([v["agent_state"]["position"] for v in g["view_points"]],np.float32) for g in goals.values()}
    sim=simulator(scene);ag=sim.get_agent(0)
    rows=[]
    try:
        for i,source in enumerate(json.loads((folder/"starts.json").read_text())):
            proposed=decisions[f"{house}_{i}"]
            for m,actions in proposed.items():
                frozen=folder/f"{i}.{m}.json"
                if frozen.exists():assert actions==json.loads(frozen.read_text())["actions"]
                else:assert actions is None
            past=prior_walk(sim,ag,np.array(source["pos"]),source["yaw"])
            if past is None:continue
            row={"house":house,"index":i,"approach_actions":len(past),"arms":{}}
            for m,actions in proposed.items():
                row["arms"][m]=execute(sim,ag,source,past,actions,views[source["oid"]])
            rows.append(row)
    finally:sim.close()
    write_once(HERE/f"private_hm_{house}.json",rows)
    print(house,len(rows),flush=True)


if __name__=="__main__":main()
