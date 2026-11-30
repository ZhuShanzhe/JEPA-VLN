"""Independent execution replay: allow a provisional turn, re-check low clearance before every forward."""
from collections import Counter
import json
import math
import os
import copy
from pathlib import Path
import sys

import numpy as np

from planner import DetourPrefix
from render import ROOT,HERE,simulator,use,ACTIONS
from routes import choices
sys.path[:0]=[str(ROOT/p) for p in ("low_memory_20261129","layout_map_bridge_20261129")]
from layout_memory import LayoutMap
from low_memory import LowMap,SWEEP


class Clearance:
    def __init__(self,low,patch):
        self.low=low
        self.patch=patch

    def sweep(self,x,z,yaw):
        state=self.low.sweep(x,z,yaw)
        lateral,forward=SWEEP.T
        s,c=math.sin(yaw),math.cos(yaw)
        cells=self.patch.query(x+c*lateral-s*forward,z+s*lateral+c*forward)
        if (cells==2).any():state["state"]="blocked"
        elif state["state"]=="unknown" and (cells==1).all():state["state"]="clear"
        return state


def relative(p,yaw,now):
    dx,_,dz=now-p
    return dx*math.cos(yaw)-dz*math.sin(yaw),-dx*math.sin(yaw)-dz*math.cos(yaw)


def approach(sim,p,yaw):
    """Supply real past observations by arriving at the same site. Navmesh is only for placing the start."""
    p=np.asarray(p,dtype=np.float64)
    for offset in (0,2,-2,3,-3,6):
        heading=yaw+offset*math.pi/6
        direction=np.array([-math.sin(heading),0.,-math.cos(heading)])
        start=np.asarray(sim.pathfinder.snap_point(p-1.5*direction))
        if not np.isfinite(start).all() or np.linalg.norm(start-(p-1.5*direction))>.18:continue
        # Preserve horizontal alignment rather than allowing a snap across a barrier.
        if np.linalg.norm((start-(p-1.5*direction))[[0,2]])>.008:continue
        obs=use(sim,start,heading)
        history=[];low=LowMap()
        turns=(3,)*offset if offset>=0 else (2,)*(-offset)
        actions=(1,)*6+turns
        h=offset*math.pi/6
        for step,a in enumerate(actions):
            prev=sim.get_agent(0).get_state().position.copy()
            x,z=relative(p,yaw,prev)
            history.append(dict(x=x,z=z,yaw=h,depth=obs["depth"].copy()))
            low.observe(obs["depth"],(x,z,h),step=step)
            obs=sim.step(ACTIONS[a])
            now=sim.get_agent(0).get_state().position
            if a==1 and np.linalg.norm((now-prev)[[0,2]])<.22:break
            h+=(1 if a==2 else -1 if a==3 else 0)*math.pi/6
        else:
            if np.linalg.norm(now-p)<.015:
                return history,low
    return None


def run(index,with_history=False):
    directory=HERE/"private"/str(index)
    jobs=json.loads((directory/"queued.json").read_text())
    source=json.loads((directory/"provenance.json").read_text())
    with np.load(directory/"routes.npz") as f:
        rgb=f["rgb"];outcomes=f["result"]
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*/"+source["scene"])
    sim=simulator(scene)
    sim.pathfinder.seed(source["seed"])
    rng=np.random.default_rng(source["seed"]); rows=[]
    try:
        for _ in range(600):
            k=len(rows)
            if k==len(jobs):break
            p=sim.pathfinder.get_random_navigable_point()
            yaw=float(rng.integers(12))*math.pi/6
            obs=use(sim,p,yaw)
            if not .45<=np.median(obs["depth"][87:118,74:118])<2.8:continue
            assert np.array_equal(obs["rgb"][...,:3],rgb[k]),"Starting image differs from frozen source"
            past=approach(sim,p,yaw) if with_history else ([],LowMap())
            if past is None:
                rows.append({});continue
            actual={}
            for idx in set(jobs[k].values()):
                if idx<0:
                    actual[idx]=dict(reason="no_route",actions=0,new=False,arrived=False)
                    continue
                initial=use(sim,p,yaw)
                plan=choices()[idx][1]
                cursor=DetourPrefix(plan,12)
                low=copy.deepcopy(past[1]);history=past[0].copy();pose=(0.,0.,0.)
                depth=initial["depth"];end_reason="arrived"
                for step,a in enumerate(plan):
                    x,z,h=pose
                    history.append(dict(x=x,z=z,yaw=h,depth=depth))
                    low.observe(depth,pose,step=step+len(past[0]))
                    patch=LayoutMap.from_depth_history(history,episode="transfer")
                    actual_action=cursor.next_action(step,12-step,pose,Clearance(low,patch),0)
                    if actual_action is None:
                        end_reason=cursor.reason
                        break
                    assert actual_action==a
                    before=sim.get_agent(0).get_state().position.copy()
                    obs=sim.step(ACTIONS[a])
                    depth=obs["depth"]
                    now=sim.get_agent(0).get_state().position
                    right,forward=relative(p,yaw,now)
                    # Simulated odometry only for this component transfer test.
                    pose=(right,forward,h+(1 if a==2 else -1 if a==3 else 0)*math.pi/6)
                    bumped=a==1 and np.linalg.norm((now-before)[[0,2]])<.22
                    if not cursor.acknowledge(step+1,a,pose,0,bumped):
                        end_reason=cursor.reason
                        break
                arrived=cursor.index==len(plan)
                if arrived:assert outcomes[k,idx,0]>0
                charged=cursor.index+int(end_reason in ("replan_after_feedback","replan_after_pose_deviation"))
                actual[idx]=dict(reason=end_reason,actions=charged,arrived=arrived,
                                 new=bool(arrived and outcomes[k,idx,1]>=.05))
            rows.append({name:actual[idx] for name,idx in jobs[k].items()})
        assert len(rows)==14
        (directory/("history_physical.json" if with_history else "physical.json")).write_text(json.dumps(rows))
    finally:sim.close()


def summarize(with_history=False):
    rows=[]
    for index in range(6):
        file="history_physical.json" if with_history else "physical.json"
        rows+=[r for r in json.loads((HERE/"private"/str(index)/file).read_text()) if r]
    result={}
    for name in rows[0]:
        result[name]=dict(origins=len(rows),arrived=sum(r[name]["arrived"] for r in rows),
                    arrived_new=sum(r[name]["new"] for r in rows),
                    charged=sum(r[name]["actions"] for r in rows),
                    reasons=dict(Counter(r[name]["reason"] for r in rows)))
    output="history_prefixes.json" if with_history else "checked_prefixes.json"
    (HERE/output).write_text(json.dumps(result,indent=2)+"\n")
    print(result)

if __name__=="__main__":
    history="--history" in sys.argv
    if sys.argv[1]=="summary":summarize(history)
    else:run(int(sys.argv[1]),history)
