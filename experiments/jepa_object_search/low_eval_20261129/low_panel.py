"""Stop-on-first-report, paired HSSD local inspection. Down and up each cost one primitive."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT/"layout_audit_20261129"
FINAL = os.environ.get("LOW_EVAL_REVISION")=="final"
ROUTE = ROOT/("low_route_v2_20261129" if FINAL else "low_route_20261129")
RUNS = HERE/("private_final" if FINAL else "private_runs")
PREFIX = "final_" if FINAL else ""
sys.path[:0]=[str(ROUTE),str(OLD),str(ROOT/"new_view_20261129")]
from panel import houses, panel, read

MODES=("grid","level_only","cached_pitch","no_cache_pitch")
if FINAL:
    MODES += ("passive","cost_aware")


def tasks(suite,index):
    if suite=="72":
        house=read(OLD/"fresh_design.json")["houses"][index]
        return house, [(str(n),OLD/"private_fresh"/"starts"/house/(str(n)+".npz"),(22,26,30)[n%3]) for n in range(24)]
    house=houses()[index]
    folder=ROOT/"new_view_20261129"/"private_render_blind60"/("blind_"+house)
    return house, [(n,folder/(n+"_sensor.npz"),int(r["budget"])) for n,r in panel(house)]


def seal():
    out={"protocol":"Fixed 72 and 94 local inspection tasks. Previous grid+strict first-report stops; same 22/26/30 cost cap. Level-only uses forward/left/right. Cached and no-cache have the same additional down 65 degree and restore controls. Each head action costs one. All target reports on level views only. No task shares a map with any other starting episode.",
         "sha256":{},"task_counts":{}}
    for suite in ("72","94"):
        h=hashlib.sha256()
        total=0
        for i in range(3):
            house,items=tasks(suite,i)
            for n,p,b in items:
                h.update(f"{house}/{n}/{b}:".encode());h.update(hashlib.sha256(p.read_bytes()).digest())
                total+=1
        assert total==int(suite)
        out["task_counts"][suite]=total
        out["sha256"]["tasks_"+suite]=h.hexdigest()
    files=[HERE/"low_panel.py",OLD/"inspection.py",ROOT/"layout_detour_v2_20261129"/"grid_policy.py",
           ROOT/"clarity_fix_20261129"/"strict_rescue.py"]
    files.extend([ROOT/"low_memory_20261129"/"low_memory.py",ROUTE/"low_inspection.py"])
    if FINAL:
        files.append(ROUTE/"equivalent_route.py")
    for p in files:
        out["sha256"][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    filename=HERE/(PREFIX+"panel_design.json")
    if filename.exists():
        assert read(filename)==out
    else:filename.write_text(json.dumps(out,indent=2)+"\n")


def simulate(suite,index,packet):
    from sample_views import simulator,inventory,ASSETS,camera,ACTION,SOURCE_H
    from pose_data import qa
    house,items=tasks(suite,index)
    sets={n:p for n,p,_ in items}
    sim=simulator(house)
    try:
        inventory(sim,ASSETS)
        ag=sim.get_agent(0)
        for msg in sys.stdin:
            cmd,val=msg.strip().split()
            if cmd=="source":
                with np.load(sets[val]) as s:
                    start,yaw,oid=s["position"].copy(),float(s["yaw"]),int(s["oid"])
                obs=camera(sim,start,yaw,SOURCE_H,0.)
                bump=False; pitch=0;labels=[]
            elif cmd=="act":
                a=int(val)
                prev=ag.get_state()
                if a in (4,5):
                    assert (a==4 and pitch==0) or (a==5 and pitch==-65)
                    pitch=-65 if a==4 else 0
                    st=ag.get_state()
                    for sensor in st.sensor_states.values():
                        sensor.rotation=st.rotation*qa(math.radians(pitch),np.array([1.,0.,0.]))
                    ag.set_state(st,reset_sensors=False,infer_sensor_states=False)
                    assert np.allclose(ag.state.position,prev.position)
                    bump=False
                else:
                    assert pitch==0 and a in (1,2,3)
                    hit=ag.act(ACTION[a])
                    bump=bool(a==1 and (hit or np.linalg.norm((ag.state.position-prev.position)[[0,2]])<.23))
                obs=sim.get_sensor_observations()
            else:
                # Scorer gets ground truth only after the decision is finalized.
                assert cmd=="score"
                np.savez(packet.with_suffix(".gt.npz"),masks=labels)
                print("scoring_ready",flush=True)
                continue
            st=ag.state
            d=st.position-start
            a=2*math.atan2(st.rotation.y,st.rotation.w)-yaw
            pose=(math.cos(yaw)*d[0]-math.sin(yaw)*d[2],-math.sin(yaw)*d[0]-math.cos(yaw)*d[2],math.atan2(math.sin(a),math.cos(a)))
            labels.append(np.packbits((obs["ids"]==oid).reshape(-1)))
            np.savez(packet,rgb=obs["rgb"][...,:3],depth=obs["depth"].squeeze(),pose=pose,bump=bump,pitch_deg=pitch)
            print("observation_ready",flush=True)
    finally:sim.close()


def run(suite,index,mode,limit=None):
    import torch
    from threadpoolctl import threadpool_limits
    from score_paired import box_grade
    if mode=="grid":
        from inspection import load_layout_inspection
        actor=load_layout_inspection()
    else:
        from low_inspection import load_low_inspection
        actor=load_low_inspection(mode=mode)
    torch.set_num_threads(1)
    house,items=tasks(suite,index)
    folder=(HERE/"private_pilot" if limit else RUNS)/suite/mode/house
    folder.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    env.pop("LD_LIBRARY_PATH",None);env.pop("PYTHONPATH",None)
    with tempfile.TemporaryDirectory(dir=folder) as tmp, threadpool_limits(limits=1):
        packet=Path(tmp)/"obs.npz"
        proc=subprocess.Popen([str(ROOT/"simulation/habitat-env/bin/python"),"-u",__file__,"sim","--suite",suite,"--index",str(index),"--packet",str(packet)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        def communicate(msg,reply):
            proc.stdin.write(msg+"\n");proc.stdin.flush()
            for line in proc.stdout:
                if line.strip()==reply:return
            raise RuntimeError("Simulator terminated before response")
        try:
            for n,src,budget in (items[:limit] if limit else items):
                dest=folder/n
                dest.mkdir(exist_ok=True)
                decision_path=dest/"score.json"
                if decision_path.exists():continue
                with np.load(src) as s:
                    box=s["box"].tolist()
                actions=[];stall=[];head=[]
                def observe(cmd,act):
                    communicate(cmd,"observation_ready")
                    with np.load(packet) as obs:
                        x,z,yaw=map(float,obs["pose"])
                        f=dict(x=x,z=z,yaw=yaw,rgb=obs["rgb"],depth=obs["depth"],bump=bool(obs["bump"]),pitch_deg=int(obs["pitch_deg"]))
                    f.update(episode=house+"/"+n, floor=0, frame_id=len(actions))
                    actions.append(act);stall.append(f["bump"]);head.append(f["pitch_deg"])
                    return f
                initial=observe("source "+n,0)
                result=actor.run(initial,box,budget-18,budget,lambda a:observe("act "+str(a),a),dest)
                used=len(actions)-1
                assert used==result["actions_used"]<=budget
                assert actions.count(4)==actions.count(5) and head[-1]==0
                assert mode not in ("grid","level_only") or 4 not in actions
                communicate("score final","scoring_ready")
                with np.load(packet.with_suffix(".gt.npz")) as gt:
                    masks=np.unpackbits(gt["masks"],axis=1).reshape(-1,192,192)
                assert len(masks)==used+1
                outcome="unreported"
                if result["status"]=="confirmed":
                    digest=read(dest/"confirmed/evidence.json")
                    assert digest["step"]==used
                    npx,inside,iou=box_grade(masks[-1],digest["box"])
                    outcome="correct" if npx>=369 and 2*inside>=npx and iou>=.30 else "false"
                low=result.get("low_counts",{})
                assert mode=="grid" or isinstance(low,dict)
                out=dict(outcome=outcome,actions=used,bumps=sum(stall),forward=actions.count(1),
                    down=actions.count(4),up=actions.count(5),ever_clear_level=bool(np.any((masks.sum((1,2))>=369)&(np.asarray(head)==0))),
                    low=low,status=result["status"])
                temp=decision_path.with_suffix(".tmp")
                temp.write_text(json.dumps(out))
                temp.replace(decision_path)
        finally:
            proc.stdin.close()
            if proc.wait(timeout=60)!=0:raise RuntimeError("Simulation failed")


def summary(suite):
    arms={};changes={};by_house=[]
    for mode in MODES:
        arms[mode]=Counter();changes[mode]=Counter();house_counts=[]
        low=Counter()
        for i in range(3):
            house,items=tasks(suite,i);counts=Counter()
            for n,p,b in items:
                folder=RUNS/suite
                result=read(folder/mode/house/n/"score.json")
                old=read(folder/"grid"/house/n/"score.json")
                status=result["outcome"];counts[status]+=1
                for k in ("actions","bumps","forward","down","up","ever_clear_level"):
                    counts[k]+=result[k]
                low.update({k:v for k,v in result["low"].items() if isinstance(v,(int,float))})
                changes[mode][old["outcome"]+"->"+status]+=1
            house_counts.append(dict(counts));arms[mode].update(counts)
        assert sum(arms[mode][k] for k in ("correct","false","unreported"))==int(suite)
        by_house.append(dict(arm=mode,houses=house_counts))
        arms[mode]["low_counts"]=dict(low)
    expected=(31,4,1268) if suite=="72" else (30,9,1790)
    assert tuple(arms["grid"][k] for k in ("correct","false","actions"))==expected
    out=dict(groups=int(suite),arms=arms,transitions=changes,by_house=by_house)
    (HERE/(PREFIX+"paired_"+suite+".json")).write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(arms))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=("run","sim","summary","freeze"))
    p.add_argument("--suite",choices=("72","94"))
    p.add_argument("--mode",choices=MODES)
    p.add_argument("--index",type=int,choices=(0,1,2))
    p.add_argument("--packet",type=Path)
    p.add_argument("--limit",type=int)
    a=p.parse_args()
    if a.cmd=="freeze":seal()
    elif a.cmd=="sim":simulate(a.suite,a.index,a.packet)
    elif a.cmd=="summary":summary(a.suite)
    else:run(a.suite,a.index,a.mode,a.limit)
