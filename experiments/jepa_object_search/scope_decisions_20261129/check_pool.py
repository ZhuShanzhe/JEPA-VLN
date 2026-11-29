"""Offline check of the scored-and-admitted alternative actions actually present at first selection."""
import argparse
import copy
import math
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"blocked_eval_20261129"))
import evaluate
from sample_views import ACTION, ASSETS, SOURCE_H, camera, inventory, simulator
sys.path.insert(0,str(ROOT/"low_memory_20261129"))
from low_memory import LowMap
from pose_data import qa


class Trial:
    def __init__(self,sim,start,yaw):
        self.sim=sim
        self.ag=sim.get_agent(0)
        self.start=start
        self.yaw=yaw

    def pose(self):
        st=self.ag.state
        d=st.position-self.start
        c,s=math.cos(self.yaw),math.sin(self.yaw)
        h=2*math.atan2(st.rotation.y,st.rotation.w)-self.yaw
        return c*d[0]-s*d[2],-s*d[0]-c*d[2],math.atan2(math.sin(h),math.cos(h))

    def execute(self,a):
        st=self.ag.get_state()
        prior=st.position.copy()
        if a in (4,5):
            for sensor in st.sensor_states.values():
                sensor.rotation=st.rotation*qa(math.radians(-65 if a==4 else 0),np.array([1.,0.,0.]))
            self.ag.set_state(st,reset_sensors=False,infer_sensor_states=False)
            bump=False
        else:
            hit=self.ag.act(ACTION[a])
            bump=bool(a==1 and (hit or np.linalg.norm((self.ag.state.position-prior)[[0,2]])<.23))
        return self.sim.get_sensor_observations(),bump

    def prefix(self,acts,bumps):
        m=LowMap()
        obs=camera(self.sim,self.start,self.yaw,SOURCE_H,0.)
        m.observe(obs["depth"],self.pose(),step=0)
        for i,a in enumerate(acts[1:],1):
            if a==4:
                e=m.sweep(*self.pose());m.mark_attempt(e["key"])
            obs,bump=self.execute(a)
            assert bump==bumps[i]
            m.observe(obs["depth"],self.pose(),pitch_deg=-65 if a==4 else 0,step=i)
        return m,self.ag.get_state()

    def route(self,plan,starts,observed,t,available,target):
        self.ag.set_state(starts,reset_sensors=False,infer_sensor_states=False)
        m=copy.deepcopy(observed)
        elapsed=0
        any_clear=False
        for a in plan:
            if elapsed>=available:
                return "budget",any_clear
            if a==1:
                e=m.sweep(*self.pose())
                if e["state"]=="unknown" and not m.attempted(e["key"]) and elapsed+3<=available:
                    m.mark_attempt(e["key"])
                    for cam_action in (4,5):
                        obs,_=self.execute(cam_action)
                        elapsed+=1
                        m.observe(obs["depth"],self.pose(),pitch_deg=-65 if cam_action==4 else 0, step=t+elapsed)
                        if cam_action==4:
                            down_state=m.sweep(*self.pose())["state"]
                    e=m.sweep(*self.pose())
                    if down_state!="clear" or e["state"]!="clear":
                        return "low_veto",any_clear
                if e["state"]!="clear":
                    return "low_veto",any_clear
            obs,bump=self.execute(a)
            elapsed+=1
            m.observe(obs["depth"],self.pose(),step=t+elapsed)
            any_clear |= bool(np.count_nonzero(obs["ids"]==target)>=369)
            if bump:
                return "physical_stall",any_clear
        assert elapsed<=available
        return ("reached_clear" if np.count_nonzero(obs["ids"]==target)>=369 else "reached_small_or_hidden"),any_clear


def run(suite,index,full):
    house,rows=evaluate.tasks(suite,index)
    sim=simulator(house)
    try:
        inventory(sim,ASSETS)
        groups=0
        for name,src,budget in rows:
            d=HERE/"private/frozen"/suite/house/name
            ref=ROOT/"blocked_eval_20261129/private/frozen"/suite/house/name
            score=evaluate.read(ref/"score.json")
            if ("first_recovery_step" not in score["low"] or score["outcome"]=="correct"
                    or score["clear_after_recovery"] or not score["low"].get("recovery_waypoints",0)):
                continue
            nodes=evaluate.read(d/"decisions.json")
            selected=[n for n in nodes if "admitted" in n]
            with np.load(src) as s:
                tr=Trial(sim,s["position"].copy(),float(s["yaw"]))
                target=int(s["oid"])
            trace=evaluate.read(ref/"trace.json")
            samples=[]
            for node in selected if full else selected[:1]:
                t=node["step"]
                assert node["left"]==budget-t and trace["pitch_deg"][t]==0
                mem,start=tr.prefix(trace["actions"][:t+1],trace["bumps"])
                states=[tr.route(p,start,mem,t,budget-t,target) for p in node["admitted"]]
                statuses,seen=zip(*states)
                i=node["admitted"].index(node["chosen"])
                result={"chosen":statuses[i],"rows":statuses}
                samples.append(dict(**result,step=t,chosen_seen=seen[i],any_seen=any(seen)))
            if full:
                first=evaluate.read(d/"pool.json")
                assert first["chosen"]==samples[0]["chosen"] and first["rows"]==list(samples[0]["rows"])
                evaluate.write(d/"pools_all.json",samples)
            else:
                evaluate.write(d/"pool.json",result)
            groups+=1
        print("checked",suite,index,groups)
    finally:
        sim.close()


if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("index",type=int)
    ap.add_argument("--all",action="store_true")
    args=ap.parse_args()
    run(args.suite,args.index,args.all)
