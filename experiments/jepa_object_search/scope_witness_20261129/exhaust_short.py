"""Exhaustive simulator check of every 0..6 remaining horizontal action sequence for short budgets."""
import argparse
from collections import Counter
import json
import os

from recheck import HERE,ROOT,read,tasks,simulator,inventory,ASSETS,Scene


def any_view(scene,state,remaining):
    # Down/up do not move the body; reporting is only evaluated with the camera returned to level.
    # Retain even stalled/sliding forward attempts. No geometry filter or artificial minimum displacement.
    visited=0
    def dfs(left):
        nonlocal visited
        visited+=1
        if scene.clear():return True
        if not left:return False
        pose=scene.agent.get_state()
        for a in (1,2,3):
            scene.restore(pose)
            scene.move(a)
            if dfs(left-1):return True
        return False
    scene.restore(state)
    found=dfs(remaining)
    if not found:assert visited==(3**(remaining+1)-1)//2
    turns_only=False
    if found:
        for turn in (2,3):
            scene.restore(state)
            for n in range(remaining+1):
                if scene.clear():
                    turns_only=True
                    break
                if n<remaining: scene.move(turn)
            if turns_only: break
    return found,visited,turns_only


def sweep(suite,i):
    house,starts=tasks(suite,i)
    selected=[]
    for name,source,budget in starts:
        path=ROOT/"blocked_eval_20261129/private/frozen"/suite/house/name
        r=read(path/"score.json")
        step=r["low"].get("first_recovery_step",0)
        if r["outcome"]!="correct" and budget-step<=6:
            selected.append((name,source,step,budget-step,read(path/"trace.json")))
    out=HERE/"private_short"/suite/house
    out.mkdir(parents=True,exist_ok=True)
    if selected:
        sim=simulator(house)
        try:
            inventory(sim,ASSETS)
            for name,source,step,remaining,trace in selected:
                scene=Scene(sim,source)
                start,_=scene.prefix(trace,step)
                found,visited,turns_only=any_view(scene,start,remaining)
                (out/(name+".json")).write_text(json.dumps(dict(visible=found,remaining=remaining,
                                                                nodes=visited,pure_turn_witness=turns_only)))
        finally:sim.close()


def summary():
    counts=Counter()
    for suite in ("72","94"):
        for i in range(3):
            house,starts=tasks(suite,i)
            for name,_,b in starts:
                path=ROOT/"blocked_eval_20261129/private/frozen"/suite/house/name
                r=read(path/"score.json")
                if r["outcome"]=="correct":continue
                step=r["low"].get("first_recovery_step",0)
                remaining=b-step
                counts["min_remaining"]=min(counts.get("min_remaining",remaining),remaining)
                if remaining>6:continue
                e=read(HERE/"private_short"/suite/house/(name+".json"))
                counts["checked"]+=1
                counts["area_reachable" if e["visible"] else "exhausted_without_area"]+=1
                counts["rendered_nodes"]+=e["nodes"]
                counts["rotation_alone_sufficient"]+=e["pure_turn_witness"]
    report=dict(counts=counts,scope="From the actual policy obstruction pose only. For <=6 remaining steps, "
                "enumerate forward/left/right primitive sequences including partial/collided motion from depth zero "
                "through the remaining horizon. Test >=369 same-instance pixels at every horizontal frame. "
                "Look-down and level never translate the agent and downward frames cannot be reported. "
                "An exhaustive negative addresses that pose/budget, not intrinsic impossibility from the episode origin.")
    (HERE/"short_horizon.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("--suite",choices=("72","94"))
    cli.add_argument("--index",type=int,choices=(0,1,2))
    args=cli.parse_args()
    if args.suite:sweep(args.suite,args.index)
    else:summary()
