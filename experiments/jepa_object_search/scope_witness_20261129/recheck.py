"""Post-hoc physical visibility and low-evidence checks. Never modifies a navigation policy."""
import argparse
from collections import Counter
import copy
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"blocked_audit_20261129"))
from witness import tasks, read, ACTION, ASSETS, SOURCE_H, camera, inventory, simulator, turns, LowMap, qa


class Scene:
    def __init__(self,sim,source):
        self.sim=sim
        self.agent=sim.get_agent(0)
        with np.load(source) as d:
            self.origin=d["position"].copy()
            self.yaw=float(d["yaw"])
            self.oid=int(d["oid"])
        camera(sim,self.origin,self.yaw,SOURCE_H,0.)

    def obs(self):
        return self.sim.get_sensor_observations()

    def restore(self,state):
        self.agent.set_state(state,reset_sensors=False,infer_sensor_states=False)

    def local(self):
        state=self.agent.get_state()
        d=state.position-self.origin
        yaw=2*math.atan2(state.rotation.y,state.rotation.w)-self.yaw
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        return c*d[0]-s*d[2],-s*d[0]-c*d[2],math.atan2(math.sin(yaw),math.cos(yaw))

    def move(self,a):
        if a in (4,5):
            state=self.agent.get_state()
            rot=qa(math.radians(-65 if a==4 else 0),np.array([1.,0.,0.]))
            for sensor in state.sensor_states.values():
                sensor.rotation=state.rotation*rot
            self.restore(state)
            return True
        before=self.agent.state.position.copy()
        hit=self.agent.act(ACTION[a])
        return a!=1 or (not hit and np.linalg.norm((self.agent.state.position-before)[[0,2]])>=.23)

    def clear(self):
        return np.count_nonzero(self.obs()["ids"]==self.oid)>=369

    def prefix(self,trace,step):
        memory=LowMap()
        for t,a in enumerate(trace["actions"][:step+1]):
            if t:
                if a==4: memory.mark_attempt(memory.sweep(*self.local())["key"])
                assert self.move(a)==(not trace["bumps"][t])
            obs=self.obs()
            pitch=trace["pitch_deg"][t]
            visible=pitch==0 and np.count_nonzero(obs["ids"]==self.oid)>=369
            assert visible==trace["posthoc_clear_level"][t]
            memory.observe(obs["depth"],self.local(),pitch_deg=pitch,step=t)
        assert trace["pitch_deg"][step]==0
        return self.agent.get_state(),memory


def guarded(scene,start,prior,route,remaining):
    scene.restore(start)
    memory=copy.deepcopy(prior)
    paid=0
    probes=0
    for a in route:
        if a==1:
            sweep=memory.sweep(*scene.local())
            if sweep["state"]=="unknown":
                if memory.attempted(sweep["key"]):
                    return "already_unresolved",probes
                if paid+3>remaining:
                    return "camera_cost",probes
                memory.mark_attempt(sweep["key"])
                for head,pitch in ((4,-65.),(5,0.)):
                    scene.move(head)
                    memory.observe(scene.obs()["depth"],scene.local(),pitch_deg=pitch)
                probes+=1
                paid+=2
                sweep=memory.sweep(*scene.local())
            if sweep["state"]!="clear":
                return sweep["state"],probes
        if paid+1>remaining:
            return "camera_cost",probes
        assert scene.move(a)
        memory.observe(scene.obs()["depth"],scene.local())
        paid+=1
    assert scene.clear() and paid<=remaining
    return "passes_low_checks",probes


def find(scene,start,center,remaining,prior):
    base_yaw=2*math.atan2(start.rotation.y,start.rotation.w)
    later=[]
    first=None
    trials=0
    def inspect(heading,path):
        nonlocal first,trials
        state=scene.agent.get_state()
        if np.linalg.norm((state.position-start.position)[[0,2]])<.35:
            return False
        delta=center-state.position
        direct=round((math.atan2(-delta[0],-delta[2])-base_yaw)/(math.pi/6))
        for h in (direct,direct-1,direct+1):
            orient=tuple(turns(h-heading))
            if len(path)+len(orient)>remaining:
                continue
            scene.restore(state)
            for a in orient: scene.move(a)
            if not scene.clear(): continue
            route=path+orient
            scene.restore(start)
            coverage=Counter()
            for a in route:
                if a==1: coverage[prior.sweep(*scene.local())["state"]]+=1
                assert scene.move(a)
            assert scene.clear() and np.linalg.norm((scene.agent.state.position-start.position)[[0,2]])>=.35
            decision,probes=guarded(scene,start,prior,route,remaining)
            row=dict(physical=True,strict=decision=="passes_low_checks",reason=decision,
                     body_actions=len(route),probes=probes,coverage=dict(coverage))
            if first is None or row["strict"]: first=row
            trials+=1
            if row["strict"] or trials>=12: return True
            # Other headings from this endpoint can yield the same low-geometry outcome.
            break
        scene.restore(state)
        return False
    for direction in (1,-1,2,-2,3,-3,4,-4,5,-5,6):
        scene.restore(start)
        opening=tuple(turns(direction))
        if len(opening)+2>remaining: continue
        for a in opening: scene.move(a)
        path=opening
        for n in range(1,min(9,remaining-len(path))+1):
            if not scene.move(1): break
            path+=(1,)
            if inspect(direction,path):
                first["witnesses_checked"]=trials
                return first
            if n in (1,2,4,6):
                later.append((scene.agent.get_state(),direction,path))
    for state,heading,first_leg in later:
        for offset in (1,-1,2,-2,3,-3,4,-4):
            scene.restore(state)
            turn=tuple(turns(offset)); path=first_leg+turn
            if len(path)>=remaining: continue
            for a in turn: scene.move(a)
            for _ in range(min(8,remaining-len(path))):
                if not scene.move(1): break
                path+=(1,)
                if inspect(heading+offset,path):
                    first["witnesses_checked"]=trials
                    return first
    answer=first or dict(physical=False,strict=False,reason="no_witness_in_search")
    answer["witnesses_checked"]=trials
    return answer


def run(suite,index):
    house,starts=tasks(suite,index)
    sim=simulator(house)
    try:
        centers={int(sid):center for items in inventory(sim,ASSETS).values() for sid,_,center in items}
        for name,source,budget in starts:
            folder=ROOT/"blocked_eval_20261129/private/frozen"/suite/house/name
            score=read(folder/"score.json")
            if score["outcome"]=="correct": continue
            trace=read(folder/"trace.json")
            step=trace["low_counts"].get("first_recovery_step",0)
            triggered="first_recovery_step" in trace["low_counts"]
            path=HERE/"private"/suite/house/(name+".json")
            if path.exists(): continue
            scene=Scene(sim,source)
            start,prior=scene.prefix(trace,step)
            witnessed=find(scene,start,centers[scene.oid],budget-step,prior)
            seen=any(trace["posthoc_clear_level"][step+1:]) if triggered else any(trace["posthoc_clear_level"])
            assert seen==(score["clear_after_recovery"] if triggered else score["ever_clear_level"])
            result=dict(triggered=triggered,visible=seen,visible_at_start=bool(trace["posthoc_clear_level"][step]),
                        selected=bool(trace["low_counts"].get("recovery_waypoints")),
                        reached=bool(trace["low_counts"].get("recovery_reached")),outcome=score["outcome"],
                        step=step,remaining=budget-step,**witnessed)
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(path)
    finally: sim.close()


def summarize():
    groups={}
    union={}
    for suite in ("72","94"):
        for i in range(3):
            house,starts=tasks(suite,i)
            for name,source,budget in starts:
                old=read(ROOT/"blocked_eval_20261129/private/frozen"/suite/house/name/"score.json")
                if old["outcome"]=="correct": continue
                row=read(HERE/"private"/suite/house/(name+".json"))
                key=("triggered" if row["triggered"] else "no_trigger") + ("/seen" if row["visible"] else "/unseen")
                c=groups.setdefault(key,Counter())
                c["cases"]+=1
                c["physical"]+=row["physical"]
                c["passes_budgeted_low_checks"]+=row["strict"]
                c["area_met_at_query_pose"]+=row["visible_at_start"]
                if row["physical"]:
                    c["witness_fully_prior_clear"]+=set(row["coverage"])=={"clear"}
                label="strict" if row["strict"] else "physical_only" if row["physical"] else "no_witness"
                stage="reached" if row["reached"] else "selected_not_reached" if row["selected"] else "no_selected"
                stage_counts=union.setdefault(key,Counter())
                stage_counts[stage+"/"+label]+=1
    assert sum(g["cases"] for g in groups.values())==109
    report=dict(method="For each unsuccessful frozen-arm episode replay until the first obstruction; start episodes without a trigger at the original sensor pose. Offline enumerate side and bent action sequences on actual physics; budget from query, at least 0.35m displacement, same target >=369 pixels at level endpoint, all forward >=0.23m/no collision. Replay up to 12 positive witnesses with the causal low map and charged tilt/restore; a pass concerns low geometry only, not online candidate generation, JEPA ranking or report identity. Finite search negatives inconclusive.",groups=groups,stage_by_evidence=union)
    (HERE/"aggregate.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("--suite", choices=("72","94"))
    cli.add_argument("--index",type=int,choices=(0,1,2))
    args=cli.parse_args()
    if args.suite:run(args.suite,args.index)
    else:summarize()
