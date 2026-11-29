"""Test turn-only solutions for all post-obstruction cases without a later area-qualified frame."""
import argparse
from collections import Counter
import json
import os
from recheck import HERE,ROOT,read,tasks,simulator,inventory,ASSETS,Scene


def run(suite,index):
    house,starts=tasks(suite,index)
    sim=simulator(house)
    out=HERE/"private_turns"/suite/house
    out.mkdir(parents=True,exist_ok=True)
    try:
        inventory(sim,ASSETS)
        for name,source,b in starts:
            folder=ROOT/"blocked_eval_20261129/private/frozen"/suite/house/name
            r=read(folder/"score.json")
            if r["outcome"]=="correct" or "first_recovery_step" not in r["low"] or r["clear_after_recovery"]:continue
            step=r["low"]["first_recovery_step"]
            scene=Scene(sim,source)
            start,_=scene.prefix(read(folder/"trace.json"),step)
            best=None
            for a in (2,3):
                scene.restore(start)
                for k in range(min(b-step,6)+1):
                    if scene.clear():
                        best=k if best is None else min(best,k)
                        break
                    if k<min(b-step,6):scene.move(a)
            (out/(name+".json")).write_text(json.dumps(dict(turn_steps=best)))
    finally:sim.close()


def summary():
    counts=Counter()
    stages={}
    turns=Counter()
    short_witnesses=[]
    for s in ("72","94"):
        for i in range(3):
            house,starts=tasks(s,i)
            for name,source,b in starts:
                p=HERE/"private"/s/house/(name+".json")
                if not p.exists():continue
                row=read(p)
                if not row["triggered"] or row["visible"]:continue
                counts["total"]+=1
                k=read(HERE/"private_turns"/s/house/(name+".json"))["turn_steps"]
                short=HERE/"private_short"/s/house/(name+".json")
                if k is not None:
                    kind="area_at_trigger" if k==0 else "turn_only"
                    turns[str(k)]+=1
                    if row["remaining"]<=6:
                        short_witnesses.append(dict(remaining=row["remaining"],turns=k))
                    counts["also_has_translation_witness"]+=row["physical"]
                elif row["strict"]:
                    kind="prior_clear_move" if set(row["coverage"])=={"clear"} else "probe_and_move"
                elif row["physical"]:kind="physical_move_low_gate_veto"
                elif short.exists() and not read(short)["visible"]:kind="proven_unavailable_remaining"
                else:kind="unknown"
                counts[kind]+=1
                stage="reached" if row["reached"] else "selected_not_reached" if row["selected"] else "no_selected"
                stages.setdefault(kind,Counter())[stage]+=1
    assert counts["total"]==51
    result=dict(protocol="51 frozen unsuccessful, actual episode never achieved target area on a later horizontal "
                "frame after first blocked decision. At the query pose try up to six yaw actions per direction "
                "within actual budget, then categorize exclusively by the least demanding verified alternative "
                "(trigger frame, pure turns, translating previously or newly cleared terrain, physical-only, short "
                "exhaustive negative, unverified). Threshold is visibility not an instance report.",counts=counts,
                by_online_stage=stages,turn_steps=turns,short_turn_witnesses=short_witnesses)
    (HERE/"turns_and_routes.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("--suite",choices=("72","94"))
    cli.add_argument("--index",type=int,choices=(0,1,2))
    args=cli.parse_args()
    if args.suite:run(args.suite,args.index)
    else:summary()
