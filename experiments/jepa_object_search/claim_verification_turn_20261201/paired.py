"""Six actual actions per method. The research worker sees current sensor packets, never labels."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import habitat_sim as hs
import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "claim_control_eval_20261130e"
METHOD = ROOT / "verify_pose_transfer_20261130c"
sys.path.insert(0, str(OLD))
from execute_hm import execute, prior_walk, LayoutMap, simulator, radius
from protocol import write_once

NAMES = {1:"move_forward",2:"turn_left",3:"turn_right"}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OnlineWorker:
    def __init__(self, packet):
        self.packet=packet
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME"):
            env.pop(key,None)
        exe=ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python"
        self.proc=subprocess.Popen([str(exe),"-u",str(METHOD/"worker.py")],env=env,
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        while True:
            line=self.proc.stdout.readline()
            if not line:raise RuntimeError("worker failed at start")
            if line.strip()=="LIVE_READY":break

    def query(self, obs, cells, pose, reference, meta):
        fields=dict(rgb=obs["rgb"][:,:,:3],depth=obs["depth"],cells=cells,map_pose=pose,scale=1.,
                    ref_pose=np.zeros(3),ref_scale=1.,ref_rgb=reference["rgb"],
                    ref_depth=reference["depth"],ref_anchor_xyz=reference["anchor"])
        np.savez(self.packet,**fields)
        self.proc.stdin.write(json.dumps(dict(path=str(self.packet),meta=meta))+"\n")
        self.proc.stdin.flush()
        while True:
            line=self.proc.stdout.readline()
            if not line:raise RuntimeError("worker did not return an action")
            if line.startswith("LIVE_RESULT "):return json.loads(line[len("LIVE_RESULT "):])

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=40):raise RuntimeError("worker exit failed")


def relative(pos,yaw,origin,base_yaw):
    dx,_,dz=np.asarray(pos)-origin
    c,s=math.cos(base_yaw),math.sin(base_yaw)
    return c*dx-s*dz,-s*dx-c*dz,math.remainder(yaw-base_yaw,math.tau)


def snapshot(sim,ag,src):
    state=hs.AgentState()
    state.position=src["pos"]
    state.rotation=quat_from_angle_axis(src["yaw"],np.array([0.,1.,0.]))
    ag.set_state(state)
    return sim.get_sensor_observations()


def measure(sim,ag,obs,oid,views):
    return {"pixels":int(np.count_nonzero(obs["semantic"]==oid)),
            "view_distance":radius(sim.pathfinder,ag.get_state().position,views)}


def play(sim,ag,src,past,ref_packet,start_key,views,worker):
    obs=snapshot(sim,ag,src)
    origin=ag.get_state().position.copy()
    yaw=base_yaw=src["yaw"]
    assert np.array_equal(obs["rgb"][:,:,:3],ref_packet["rgb"])
    l,t,r,b=np.rint((np.array([ref_packet["box"][0],ref_packet["box"][1]]*2)+
               np.array([-1,-1,1,1])*np.tile(ref_packet["box"][2:4],2)/2)*192).astype(int)
    assert np.array_equal(ref_packet["rgb"][t:b,l:r],ref_packet["crop"])
    ref=dict(rgb=ref_packet["rgb"],anchor=ref_packet["anchor"],depth=obs["depth"].copy())
    observations=[measure(sim,ag,obs,src["oid"],views)]
    actions=[];reasons=[];bumps=[];frames=past.copy()
    for i in range(6):
        pos=ag.get_state().position.copy()
        frames.append((pos.copy(),yaw,obs["depth"].copy()))
        local=[]
        for p,h,d in frames:
            x,z,rel_yaw=relative(p,h,pos,yaw)
            local.append(dict(x=x,z=z,yaw=rel_yaw,depth=d))
        cells=LayoutMap.from_depth_history(local,episode="real-prefix").cells
        x,z,h=relative(pos,yaw,origin,base_yaw)
        # Same aligned local odometry for both arms; anonymized token resets the lease.
        pose=np.array([z,-x,h])
        if worker:
            meta=dict(step=i,remaining=6-i,epoch=0,token=[start_key,"candidate"],previous=actions[-1] if i else None,
                      bump=bumps[-1] if i else False,ref_box=[int(v) for v in (l,t,r,b)])
            reply=worker.query({"rgb":obs["rgb"],"depth":obs["depth"]},cells,pose,ref,meta)
        else:reply={"action":None,"reason":"matched_turn_fallback"}
        hook_action=reply.get("action")
        assert hook_action in (None,1,2,3)
        action=hook_action if hook_action in (1,2,3) else 2
        obs=sim.step(NAMES[action]);actions.append(action);reasons.append(reply["reason"])
        yaw+=math.pi/6*((action==2)-(action==3))
        p=ag.get_state().position
        bumps.append(bool(action==1 and np.linalg.norm((p-pos)[[0,2]])<.22))
        observations.append(measure(sim,ag,obs,src["oid"],views))
    return dict(samples=observations,actions=actions,reasons=reasons,bumps=bumps)


def main(house):
    method=ROOT/"claim_control_20261130e/controlled_agent.py"
    base=ROOT/"report_reverify_20261130c/reverify_agent.py"
    assert "return None" in method.read_text().split("class MatchedTurnAgent",1)[1]
    assert "action=candidate_action if candidate_action in (1,2,3) else 2" in base.read_text()
    hashes=read(OLD/"private_frozen_sources.json")
    for path in [METHOD/"private"/str(house)/"starts.json", METHOD/"execution.py",METHOD/"collect.py"]:
        assert digest(path)==hashes[str(path.relative_to(ROOT))]
    pred=OLD/"private_predictions.json"
    assert digest(pred)==read(OLD/"prediction_hash.json")["sha256"]
    previous=read(OLD/f"private_hm_{house}.json"); choices=read(pred)["hm"]
    case=read(ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json")["rows"][house]
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*"+case["scene"]+"*/*.basis.glb")
    goals=read(Path(os.environ["MOST_DATASET_DIR"])/case["scene"]/"goals.json")["goals"]
    vps={g["object_id"]:np.array([v["agent_state"]["position"] for v in g["view_points"]],np.float32) for g in goals.values()}
    sim=simulator(scene);ag=sim.get_agent(0)
    out=[]
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            worker=OnlineWorker(Path(td)/"current.npz")
            try:
                for old in previous:
                    i=old["index"];key=f"{house}_{i}"
                    src=read(METHOD/"private"/str(house)/"starts.json")[i]
                    past=prior_walk(sim,ag,np.array(src["pos"]),src["yaw"])
                    assert past is not None and len(past)==old["approach_actions"]
                    views=vps[src["oid"]]
                    # Reproduce the previous sealed route check before running the new online control.
                    audit=execute(sim,ag,src,past,choices[key]["jepa"],views)
                    assert audit==old["arms"]["jepa"]
                    with np.load(OLD/"private_inputs"/f"hm_{key}.npz") as f:
                        assert set(f.files)=={"rgb","crop","box","anchor","cells"}
                        jepa=play(sim,ag,src,past,f,key,views,worker)
                        turn=play(sim,ag,src,past,f,key,views,None)
                    assert jepa["samples"][0]==turn["samples"][0]
                    assert all(abs(v["view_distance"]-turn["samples"][0]["view_distance"])<1e-5 for v in turn["samples"])
                    out.append(dict(index=i,house=house,prior_steps=len(past),jepa=jepa,turn=turn))
            finally:worker.close()
    finally:sim.close()
    write_once(HERE/f"private_{house}.json",out)
    print(house,len(out),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main(int(sys.argv[1]))
