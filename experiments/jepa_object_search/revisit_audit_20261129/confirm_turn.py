"""Trace the frozen confirmation gate on the actual area-qualified image; grade after the run."""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from replay import HERE,ROOT,REVISIT,EVAL,tasks,physics,load,read,write


def lookup():
    targets=read(ROOT/"joint_eval_20261129/private/prespecified.json")
    key,=[Path(k) for k,v in targets.items() if v=="turn"]
    suite,house,name=key.parts
    for i in range(3):
        h,items=tasks(suite,i)
        if h==house:
            row,=[row for row in items if row[0]==name]
            return key,suite,house,i,row
    raise ValueError("missing episode")


def observe():
    key,s,house,i,row=lookup()
    trace=read(REVISIT/key/"trace.json")
    entry=load("revisit_entry",EVAL/"panel.py")
    entry.install()
    actor=physics.load_trained()
    runner=actor.run
    factory=actor.verifier
    current=[0]
    observed={}
    def track_initial(*args):
        v=factory(*args)
        wrapped=v.observe
        def track(*args):
            out=wrapped(*args)
            if trace["posthoc_clear_level"][current[0]]:
                diag={k:out.get(k) for k in ("accept","candidate","reason","memory_state","p_clear","p_same","p_initial","estimated_pixels")}
                diag["box"]=list(map(int,out["box"])) if out.get("box") is not None else None
                observed[current[0]]=diag
            return out
        v.observe=track
        return v
    def track_run(source,source_box,forward_steps,budget,move,directory):
        def track(a):
            frame=move(a)
            current[0]=frame["frame_id"]
            return frame
        return runner(source,source_box,forward_steps,budget,track,directory)
    with TemporaryDirectory(dir=HERE/"private") as tmp:
        temp=Path(tmp)
        shutil.copyfile(EVAL/"joint_freeze.json",temp/"joint_freeze.json")
        with patch.object(actor,"verifier",track_initial),patch.object(actor,"run",track_run),patch.object(physics,"HERE",temp),patch.object(physics,"tasks",return_value=(house,[row])),patch.object(physics,"load_trained",return_value=actor):
            physics.run("joint",s,i)
        for f in ("trace.json","score.json"):assert read(REVISIT/key/f)==read(temp/"private/joint"/key/f)
    assert set(observed)=={n for n,v in enumerate(trace["posthoc_clear_level"]) if v}
    from frame_confirm import thresholds
    write(HERE/"private/turn_gate.json",dict(frames=observed,threshold=float(thresholds()["threshold"])))


def grade():
    key,s,house,i,(n,source,b)=lookup()
    sys.path.insert(0,str(ROOT/"scope_witness_20261129"))
    from recheck import Scene, ASSETS, inventory,simulator
    sys.path.insert(0,str(ROOT/"refined_confirmation_20261129"))
    from score_paired import box_grade
    trace=read(REVISIT/key/"trace.json")
    data=read(HERE/"private/turn_gate.json")
    checked=[]
    sim=simulator(house)
    try:
        inventory(sim,ASSETS)
        for step,value in data["frames"].items():
            scene=Scene(sim,source)
            scene.prefix(trace,int(step))
            mask=scene.obs()["ids"]==scene.oid
            box=value.pop("box")
            diagnostic=dict(step=int(step),area=int(mask.sum()),**value)
            if box is not None:
                area,inside,iou=box_grade(mask,box)
                diagnostic.update(target_coverage=inside/area,bbox_iou=float(iou),
                                  bbox_meets_all_oracle_criteria=bool(area>=369 and 2*inside>=area and iou>=.30))
            else:diagnostic["bbox_meets_all_oracle_criteria"]=False
            checked.append(diagnostic)
    finally:sim.close()
    write(HERE/"turn_confirmation.json",dict(gate_threshold=data["threshold"],frames=checked))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("cmd",choices=["observe","grade"])
    a=cli.parse_args()
    observe() if a.cmd=="observe" else grade()
