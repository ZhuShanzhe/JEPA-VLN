"""Physically execute fixed candidate routes in scanned HM3D rooms, without an instance cue."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import habitat_sim as hs
from habitat_sim.utils.common import quat_from_angle_axis
import magnum as mn
import numpy as np
import quaternion

from routes import choices

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"layout_map_bridge_20261129"))
from layout_memory import LayoutMap

N=192
ACTIONS={1:"move_forward",2:"turn_left",3:"turn_right"}

def simulator(scene):
    config=hs.SimulatorConfiguration()
    config.scene_id=str(scene)
    config.scene_dataset_config_file=os.environ["HM3D_SCENE_DATASET"]
    config.allow_sliding=False
    agent=hs.agent.AgentConfiguration()
    for name,kind in (("rgb",hs.SensorType.COLOR),("depth",hs.SensorType.DEPTH)):
        sensor=hs.CameraSensorSpec()
        sensor.uuid=name
        sensor.sensor_type=kind
        sensor.position=mn.Vector3(0,1.31,0)
        sensor.hfov=mn.Deg(90)
        sensor.resolution=[N,N]
        agent.sensor_specifications.append(sensor)
    for name,amount in zip(ACTIONS.values(),(.25,30,30)):
        agent.action_space[name].actuation.amount=amount
    sim=hs.Simulator(hs.Configuration(config,[agent]))
    assert sim.pathfinder.is_loaded
    return sim

def use(sim,position,yaw):
    state=hs.AgentState()
    state.position=position
    state.rotation=quat_from_angle_axis(yaw,np.array([0,1.,0]))
    sim.get_agent(0).set_state(state)
    return sim.get_sensor_observations()

def surfaces(sim,depth):
    """Subsample actual visible terminal surfaces with uniform image-plane weighting."""
    v,u=np.mgrid[10:N-10:4,10:N-10:4]
    z=depth[v,u]
    ray=np.stack([(u+.5-N/2)/(N/2),-(v+.5-N/2)/(N/2),-np.ones_like(z)],axis=-1)
    ok=np.isfinite(z)&(z>.12)&(z<6)
    pose=sim.get_agent(0).get_state().sensor_states["depth"]
    return (ray[ok]*z[ok,None])@quaternion.as_rotation_matrix(pose.rotation).T+pose.position

def behind(panorama,points):
    """Count pixels genuinely behind a surface from the start; unseen vertical angles do not count."""
    blocked=np.zeros(len(points),bool)
    known=np.zeros_like(blocked)
    for origin,rot,depth in panorama:
        local=(points-origin)@rot
        z=-local[:,2]
        uv=N/2+local[:,:2]*np.array([N/2,-N/2])/np.maximum(.001,z[:,None])
        u,v=np.floor(uv).astype(int).T
        inside=(z>.12)&(u>=2)&(u<N-2)&(v>=2)&(v<N-2)
        u,v=u[inside],v[inside]
        # Maximum neighbouring distance is conservative at object silhouettes.
        front=np.maximum.reduce([depth[v+dy,u+dx] for dx,dy in ((0,0),(0,-1),(1,0),(-1,0),(0,1))])
        valid=np.isfinite(front)&(front>.12)
        known[inside]|=valid
        blocked[inside]|=valid&(z[inside]>front+.23)
    return float(blocked.sum()/max(1,len(points)))

def collect(index):
    scenes=Path(os.environ["SCENE_ROOT"])
    previous={r["scene"] for r in json.loads((ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json").read_text())["rows"]}
    paths=sorted((p for p in scenes.glob("*/*.basis.glb") if p.name.split(".")[0] not in previous),
                 key=lambda p:hashlib.sha256(("transfer-no-cue-v1:"+p.name).encode()).digest())
    scene=paths[index]
    seed=730861+index
    rng=np.random.default_rng(seed)
    sim=simulator(scene);sim.pathfinder.seed(seed)
    folder=HERE/"private"/str(index)
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    try:
        for attempt in range(600):
            if len(rows)==14:break
            position=sim.pathfinder.get_random_navigable_point()
            yaw=float(rng.integers(12))*math.pi/6
            current=use(sim,position,yaw)
            depth=current["depth"].copy()
            distance=np.median(depth[87:118,74:118])
            if not (.45<=distance<2.8):continue
            rgb=current["rgb"][:,:,:3].copy()
            patch=LayoutMap.from_depth_history([dict(x=0.,z=0.,yaw=0.,depth=depth)],episode="transfer")
            # Diagnostic panorama available only to the offline evaluator.
            panorama=[]
            for i in range(8):
                img=use(sim,position,yaw+i*math.pi/4)
                state=sim.get_agent(0).get_state().sensor_states["depth"]
                panorama.append((state.position.copy(),quaternion.as_rotation_matrix(state.rotation),img["depth"].copy()))
            output=[]
            for name,plan in choices():
                img=use(sim,position,yaw)
                reached=True
                for steps,action in enumerate(plan,1):
                    old=sim.get_agent(0).get_state().position.copy()
                    img=sim.step(ACTIONS[action])
                    now=sim.get_agent(0).get_state().position
                    if action==1 and np.linalg.norm((now-old)[[0,2]]) < .22:
                        reached=False;break
                amount=0.
                if reached and np.linalg.norm((now-position)[[0,2]])>=.5:
                    amount=behind(panorama,surfaces(sim,img["depth"]))
                output.append([int(reached),amount,steps])
            rows.append(dict(rgb=rgb,cells=patch.cells.copy(),out=output))
        assert len(rows)==14
        np.savez_compressed(folder/"routes.npz",rgb=np.stack([r["rgb"] for r in rows]),cells=np.stack([r["cells"] for r in rows]),
                             result=np.asarray([r["out"] for r in rows],np.float32))
        (folder/"provenance.json").write_text(json.dumps(dict(scene=scene.name,seed=seed,origins=len(rows),attempts=attempt+1)))
    finally:sim.close()
    print("scene cohort",index,"origins",len(rows),flush=True)

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("index",type=int,choices=range(6))
    collect(p.parse_args().index)
