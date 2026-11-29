"""Identify the first stage that dropped the known rotation, without changing the decision."""
import argparse
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from joint_panel import HERE, ROOT, ROUTE, TRAIN, physics, tasks, read, write


def case():
    key, = [Path(k) for k,kind in read(HERE/"private/prespecified.json").items() if kind=="turn"]
    suite,house,name=key.parts
    for i in range(3):
        h,items=tasks(suite,i)
        if house==h:
            row, = [it for it in items if it[0]==name]
            return key,suite,house,i,row
    raise ValueError("case is absent")


def physical():
    sys.path.insert(0,str(ROOT/"scope_witness_20261129"))
    from recheck import Scene, simulator, inventory, ASSETS
    key,suite,house,i,(name,source,budget)=case()
    trace=read(HERE/"private/joint"/key/"trace.json")
    t=trace["low_counts"]["first_recovery_step"]
    sim=simulator(house)
    try:
        inventory(sim,ASSETS)
        scene=Scene(sim,source)
        start,_=scene.prefix(trace,t)
        hits=[]
        for a in (2,3):
            scene.restore(start)
            for length in range(1,min(budget-t,6)+1):
                scene.move(a)
                visible=int(np.count_nonzero(scene.obs()["ids"] == scene.oid))
                if visible>=369:
                    hits.append(dict(action=a,length=length,area=visible))
        assert hits and min(v["length"] for v in hits)==2
        write(HERE/"private/turn_witnesses.json",hits)
    finally:
        sim.close()


def diagnose():
    sys.path[:0]=[str(ROUTE),str(TRAIN),str(ROOT/"scope_decisions_20261129")]
    from replay import return_tap
    from blocked_inspection import load_blocked_inspection
    actor=load_blocked_inspection()
    import joint_waypoint as w
    key,suite,house,i,row=case()
    ref=HERE/"private/joint"/key
    t=read(ref/"score.json")["low"]["first_recovery_step"]
    witness=read(HERE/"private/turn_witnesses.json")
    results=[]
    def observe(d):
        history=d["history"]
        if history[-1]["frame_id"] !=t:
            return
        current=history[-1]
        options=d["options"]
        plans=[tuple(q.actions) for q in options]
        checked=set(d["order"])
        allowed={d["order"][j] for j in d["accepted"]}
        for v in witness:
            plan=(v["action"],)*v["length"]
            h=next(h for h in range(-6,7) if tuple(w.turns(h))==plan) if len(plan)<6 else 6
            end=w.position(current)
            yaw=current["yaw"]+h*w.TURN
            matched=[(int(f["frame_id"]),float(np.linalg.norm(w.position(f)-end))) for f in history
                     if np.linalg.norm(w.position(f)-end)<.16 and math.cos(f["yaw"]-yaw)>math.cos(math.radians(14))]
            excluded=any(np.linalg.norm(x-end)<.16 and (y is None or math.cos(y-yaw)>math.cos(math.radians(14)))
                         for x,y in d["excluded"])
            idx=plans.index(plan) if plan in plans else None
            stage=("selected" if idx==d["idx"] else "score" if idx in allowed else "depth" if idx in checked
                   else "shortlist" if idx is not None else "visited" if matched else "excluded" if excluded else "not generated")
            results.append(dict(**v,stage=stage,closest_previous_distance_m=round(min(x[1] for x in matched),4)
                                if matched else None,previous_pose_matches=len(matched)))
    tapped=return_tap(w.choose,observe)
    import shutil
    with TemporaryDirectory(dir=HERE/"private") as tmp:
        path=Path(tmp)
        shutil.copyfile(HERE/"joint_freeze.json",path/"joint_freeze.json")
        with patch.object(w,"choose",tapped),patch.object(physics,"HERE",path),patch.object(physics,"tasks",return_value=(house,[row])),patch.object(physics,"load_trained",return_value=actor):
            physics.run("joint",suite,i)
        for f in ("score.json","trace.json"):
            assert read(ref/f)==read(path/"private/joint"/key/f)
    assert len(results)==len(witness)
    write(HERE/"turn_explanation.json",dict(first_blockage=t,remaining=row[-1]-t,
          shortest_turns=min(v["length"] for v in results),qualified_orientations=results))


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("cmd",choices=["physical","diagnose"])
    a=cli.parse_args()
    physical() if a.cmd=="physical" else diagnose()
