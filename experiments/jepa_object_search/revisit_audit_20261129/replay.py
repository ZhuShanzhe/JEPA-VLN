"""Capture admitted decisions for the prespecified seven; optionally branch each action set in Habitat."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from compare import HERE,ROOT,REVISIT,EVAL,read

sys.path.insert(0,str(ROOT/"joint_eval_20261129"))
from joint_panel import tasks,physics


def write(f,v):
    f.parent.mkdir(parents=True,exist_ok=True)
    f.write_text(json.dumps(v,indent=2)+"\n")


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def selected(suite,index):
    house,all_items=tasks(suite,index)
    wanted=read(ROOT/"joint_eval_20261129/private/prespecified.json")
    items={n:(n,source,b) for n,source,b in all_items if str(Path(suite)/house/n) in wanted}
    return house,items,wanted


def capture(suite,index):
    house,items,wanted=selected(suite,index)
    if not items:return
    entry=load("revisit_entry",EVAL/"panel.py")
    tap=load("previous_tap",ROOT/"scope_decisions_20261129/replay.py").return_tap
    entry.install()
    import joint_waypoint as w
    actor=physics.load_trained()
    records=defaultdict(list)
    def observe(d):
        frame=d["history"][-1]
        n=frame["episode"].rsplit("/",1)[-1]
        plans=d.get("options",[])
        order=d.get("order",[])
        accepted=[order[j] for j in d.get("accepted",[])]
        idx=d.get("idx")
        output=dict(t=int(frame["frame_id"]),left=d["remaining"],
                    plans=[list(plans[i].actions) for i in accepted],
                    chosen=accepted.index(idx) if idx is not None else None)
        if wanted[str(Path(suite)/house/n)]=="turn":
            lookup=[list(p.actions) for p in plans]
            j=lookup.index([2,2]) if [2,2] in lookup else None
            adjusted=[float(d["scores"][i]*d["pcheck"][order.index(i)]) for i in accepted]
            rank=sorted(range(len(accepted)),key=lambda k:(-adjusted[k],len(plans[accepted[k]].actions)))
            witness=dict(after_geometry=j is not None,generated=len(plans),shortlisted=len(order),admitted=len(accepted),
                         chosen_actions=lookup[idx] if idx is not None else None)
            if j is not None:
                witness.update(in_shortlist=j in order,passed_check=j in accepted,model_rank=d["ordered"].index(j)+1,
                               similarity=float(plans[j].similarity),model_score=float(d["scores"][j]))
                if j in accepted:
                    witness.update(decision_rank=rank.index(accepted.index(j))+1,
                                   top_score=adjusted[rank[0]],top_similarity=float(plans[idx].similarity),
                                   without_soft_penalty_rank=sorted(range(len(accepted)),key=lambda k:
                                       (-adjusted[k]/(1-.25*plans[accepted[k]].similarity),len(plans[accepted[k]].actions))).index(accepted.index(j))+1)
            output["witness"]=witness
        records[n].append(output)
    with TemporaryDirectory(dir=HERE/"private") as temp:
        t=Path(temp)
        shutil.copyfile(EVAL/"joint_freeze.json",t/"joint_freeze.json")
        with patch.object(w,"choose",tap(w.choose,observe)), patch.object(physics,"HERE",t), patch.object(physics,"tasks",return_value=(house,list(items.values()))),patch.object(physics,"load_trained",return_value=actor):
            physics.run("joint",suite,index)
        for n,source,b in items.values():
            key=Path(suite)/house/n
            for f in ("score.json","trace.json"):
                assert read(REVISIT/key/f)==read(t/"private/joint"/key/f)
            notes=records[n]
            assert sum(d["chosen"] is not None for d in notes)==read(REVISIT/key/"score.json")["low"].get("recovery_waypoints",0)
            write(HERE/"private"/key/"decisions.json",notes)


def branch(suite,index):
    house,items,_=selected(suite,index)
    if not items:return
    sys.path.insert(0,str(ROOT/"scope_decisions_20261129"))
    from check_pool import simulator,inventory,Trial,ASSETS
    sim=simulator(house)
    try:
        inventory(sim,ASSETS)
        for n,src,b in items.values():
            key=Path(suite)/house/n
            tr=read(REVISIT/key/"trace.json")
            decisions=read(HERE/"private"/key/"decisions.json")
            with np.load(src) as d:
                trial=Trial(sim,d["position"].copy(),float(d["yaw"]))
                oid=int(d["oid"])
            rows=[]
            for node in decisions:
                if node["chosen"] is None:continue
                t=node["t"]
                mem,start=trial.prefix(tr["actions"][:t+1],tr["bumps"][:t+1])
                boxes=[trial.route(p,start,mem,t,b-t,oid) for p in node["plans"]]
                j=node["chosen"]
                rows.append(dict(selected=boxes[j][1],any=any(v for _,v in boxes)))
            write(HERE/"private"/key/"pools.json",rows)
    finally:
        sim.close()


def summarize():
    ids=read(ROOT/"joint_eval_20261129/private/prespecified.json")
    groups=Counter()
    turn=None
    for key,kind in ids.items():
        nodes=read(HERE/"private"/key/"decisions.json")
        rows=read(HERE/"private"/key/"pools.json")
        score=read(REVISIT/key/"score.json")
        coverage="selected" if any(d["selected"] for d in rows) else "alternate" if any(d["any"] for d in rows) else "none"
        groups[f'{coverage}/{score["outcome"]}/'+("area" if score["ever_clear_level"] else "no area")]+=1
        if kind=="turn":
            t=score["low"]["first_recovery_step"]
            node=next(d for d in nodes if d["t"]==t)
            trace=read(REVISIT/key/"trace.json")
            turn=dict(first_trigger_step=t,remaining=node["left"],target_path=[2,2],verified_target_px=454,
                      first_decision=node["witness"],two_left_executed=trace["actions"][t+1:t+3]==[2,2],
                      at_two_left_area=trace["posthoc_clear_level"][t+2] if trace["actions"][t+1:t+3]==[2,2] else None,
                      online_reached_area=score["ever_clear_level"],report=score["outcome"])
    assert sum(groups.values())==7 and turn is not None
    write(HERE/"mechanisms.json",dict(seven=groups,turn=turn))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("cmd",choices=["capture","branch","summary"])
    cli.add_argument("suite",nargs="?")
    cli.add_argument("index",type=int,nargs="?")
    a=cli.parse_args()
    os.umask(0o077)
    (HERE/"private").mkdir(exist_ok=True)
    if a.cmd=="summary":summarize()
    elif a.cmd=="capture":capture(a.suite,a.index)
    else:branch(a.suite,a.index)
