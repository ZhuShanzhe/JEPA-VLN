"""Offline controlled instance-cue probe in HM3D. No labels enter route generation or scoring."""
import json
import math
import os
from pathlib import Path
import sys

import habitat_sim as hs
import magnum as mn
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis
from pose_menu import menu

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"layout_map_bridge_20261129"))
from layout_memory import LayoutMap


def simulator(scene):
    c=hs.SimulatorConfiguration()
    c.scene_id=str(scene)
    c.scene_dataset_config_file=os.environ["HM3D_SCENE_DATASET"]
    c.allow_sliding=False
    agent=hs.agent.AgentConfiguration()
    for name,kind in (("rgb",hs.SensorType.COLOR),("depth",hs.SensorType.DEPTH),("semantic",hs.SensorType.SEMANTIC)):
        s=hs.CameraSensorSpec(); s.uuid=name; s.sensor_type=kind
        s.position=mn.Vector3(0,1.31,0); s.hfov=mn.Deg(90); s.resolution=[192,192]
        agent.sensor_specifications.append(s)
    for k,v in (("turn_left",30),("turn_right",30),("move_forward",.25)):
        agent.action_space[k].actuation.amount=v
    return hs.Simulator(hs.Configuration(c,[agent]))


def radius(pf,p,views):
    path=hs.MultiGoalShortestPath();path.requested_start=np.asarray(p,np.float32);path.requested_ends=views
    return float(path.geodesic_distance) if pf.find_path(path) else float("inf")


def run(index):
    row=json.loads((ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json").read_text())["rows"][index]
    d=Path(os.environ["MOST_DATASET_DIR"])/row["scene"]
    q,=[x for x in json.loads((d/"queries.json").read_text())["queries"] if x["query_id"]==row["query_id"]]
    objs={g["object_id"]:g for g in json.loads((d/"goals.json").read_text())["goals"].values()}
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*"+row["scene"]+"*/*.basis.glb")
    sim=simulator(scene);pf=sim.pathfinder;ag=sim.get_agent(0)
    dest=HERE/"private"/str(index);dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(307027+index);count=0;records=[]
    try:
        for oid in q["target_object_ids"]:
            g=objs[oid]; target=np.array(g["position"])
            views=np.array([v["agent_state"]["position"] for v in g["view_points"]],dtype=np.float32)
            if not len(views):continue
            kept=[]
            for attempt in range(140):
                origin=views[rng.integers(len(views))]
                a=rng.uniform(-math.pi,math.pi);r=rng.uniform(.45,1.75)
                desired=origin+[r*math.cos(a),0,r*math.sin(a)]
                start=np.asarray(pf.snap_point(desired))
                if not np.isfinite(start).all() or np.linalg.norm(start-desired)>.30:continue
                dist=radius(pf,start,views)
                if not .30<=dist<=2.2 or any(np.linalg.norm(start-s)<.45 for s in kept):continue
                h=math.atan2(-(target[0]-start[0]),-(target[2]-start[2]))+rng.choice((-1,0,1))*math.pi/6
                state=hs.AgentState();state.position=start;state.rotation=quat_from_angle_axis(h,np.array([0.,1.,0.]))
                ag.set_state(state);obs=sim.get_sensor_observations()
                sy,sx=np.where(obs["semantic"]==oid)
                if len(sx)<12 or len(sx)>.15*192**2:continue
                l,t,bx,b=int(sx.min()),int(sy.min()),int(sx.max()+1),int(sy.max()+1)
                if min(bx-l,b-t)<3:continue
                u=(l+bx)/2;v=(t+b)/2;iu,iv=int(u),int(v)
                z=float(np.median(obs["depth"][iv-1:iv+2,iu-1:iu+2]))
                if not .15<z<10:continue
                anchor=np.array([(u-96)*z/96,(96-v)*z/96,z]);box=np.array([u/192,v/192,(bx-l)/192,(b-t)/192,z])
                maps=LayoutMap.from_depth_history([dict(x=0.,z=0.,yaw=0.,depth=obs["depth"])],episode="controlled")
                rgb=obs["rgb"][...,:3].copy();snapshot=ag.get_state();out=[]
                if "--starts" in sys.argv:
                    with np.load(dest/f"{count}.npz") as original:
                        assert np.array_equal(rgb,original["rgb"]) and np.allclose(anchor,original["anchor"])
                    records.append(dict(pos=start.tolist(),yaw=float(h),oid=int(oid)))
                    kept.append(start.copy());count+=1
                    if len(kept)>=4:break
                    continue
                for plan in menu(anchor):
                    ag.set_state(snapshot,reset_sensors=False,infer_sensor_states=False)
                    reached=True
                    for cost,act in enumerate(plan,1):
                        before=ag.get_state().position.copy()
                        after=sim.step({1:"move_forward",2:"turn_left",3:"turn_right"}[act])
                        p=ag.get_state().position
                        if act==1 and np.linalg.norm((p-before)[[0,2]])<.22:
                            reached=False;break
                    npx=np.count_nonzero(after["semantic"]==oid)
                    near=radius(pf,p,views)
                    out.append([reached,npx,near,cost])
                np.savez_compressed(dest/f"{count}.npz",rgb=rgb,crop=rgb[t:b,l:bx],anchor=anchor,box=box,cells=maps.cells,
                                    outcomes=np.array(out),initial_distance=dist,initial_pixels=len(sx))
                kept.append(start.copy());count+=1
                if len(kept)>=4:break
        print("panel",index,"origins",count,flush=True)
        if "--starts" in sys.argv:
            assert len(records)==len(list(dest.glob("*.npz")))
            (dest/"starts.json").write_text(json.dumps(records))
    finally:sim.close()


if __name__=="__main__":
    os.umask(0o077)
    run(int(sys.argv[1]))
