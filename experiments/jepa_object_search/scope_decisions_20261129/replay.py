"""Observe frozen Python decisions at return without editing their source; require identical receipts."""
import argparse
import ast
from collections import Counter
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REF=ROOT/"blocked_eval_20261129"
sys.path.insert(0,str(REF))
import evaluate


def return_tap(function, observer):
    # The copied function gets the observer as a global. Its original return expression is untouched.
    fn=ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    class Tap(ast.NodeTransformer):
        def visit_Return(self,node):
            return [ast.Expr(ast.Call(ast.Name("on_return",ast.Load()),[ast.Call(ast.Name("locals",ast.Load()),[],[])],[])),node]
    tree=ast.fix_missing_locations(ast.Module(body=[Tap().visit(fn)],type_ignores=[]))
    scope=dict(inspect.unwrap(function).__globals__,on_return=observer)
    exec(compile(tree,"<read-only-decision-probe>","exec"),scope)
    return scope[fn.name]


def evaluate_house(suite,index):
    import torch
    torch.set_num_threads(1)
    import blocked_inspection
    original_factory=blocked_inspection.load_blocked_inspection
    # Loads dependency modules before importing the frozen waypoint implementation.
    model=original_factory()
    import new_waypoint as w

    official=evaluate.read(REF/"frozen_freeze.json")
    assert all(evaluate.sha(ROOT/f)==h for f,h in official["source"].items())
    house,items=evaluate.tasks(suite,index)
    cases=[]
    for name,src,budget in items:
        r=evaluate.read(REF/"private/frozen"/suite/house/name/"score.json")
        if r["outcome"]!="correct" and "first_recovery_step" in r["low"]:
            cases.append((name,src,budget))
    by_case={}
    current={}

    def record(d):
        frame=d["history"][-1]
        name=frame["episode"].rsplit("/",1)[-1]
        entry=dict(step=int(frame["frame_id"]),left=d["remaining"], reasons=dict(current),
                   geometry=len(d.get("plans",())), scored=len(d.get("order",())), checked_ok=len(d.get("admissible",())))
        if "p" in d and "j" in d:
            entry["chosen"]=list(d["p"])
            entry["admitted"]=[list(d["plans"][d["order"][j]]) for j in d["admissible"]]
            assert entry["chosen"] in entry["admitted"]
            entry["chosen_sight_penalty"]=bool(d["blocked_sight"][d["order"][d["j"]]])
        by_case.setdefault(name,[]).append(entry)
        current.clear()

    def captured_candidates(history,target,remaining,patch_map,memory,excluded):
        routes=[]
        original=w.known_routes
        def capture(*args):
            vals=original(*args)
            routes.extend(vals)
            return vals
        with patch.object(w,"known_routes",new=capture):
            plans,support=w.candidates(history,target,remaining,patch_map,memory,excluded)
        current["enumerated"]=len(routes)
        # Count mutually exclusive rejection reasons in the frozen order; assert survivors unchanged.
        counts=Counter()
        import math
        import numpy as np
        xy=w.position(history[-1])
        yaw=history[-1]["yaw"]
        visits=np.array([w.position(f) for f in history])
        kept=[]
        measured={}
        for p in routes:
            pts=w.path(p)@w.axes(yaw)+xy
            end=pts[-1]
            if np.min(np.linalg.norm(visits-end,axis=1))<.21:
                counts["visited"]+=1
                continue
            if any(np.linalg.norm(point-end)<.23 for point in excluded):
                counts["excluded_goal"]+=1
                continue
            legs=np.diff(np.vstack([xy,pts]),axis=0)
            unknown=False
            for start,delta in zip(pts-legs,legs):
                key=(*np.round(start,5),*np.round(delta,5))
                if key not in measured:
                    measured[key]=memory.sweep(*start,math.atan2(-delta[0],delta[1]))
                ev=measured[key]
                if ev["state"]=="blocked":
                    counts["known_low_obstacle"]+=1
                    break
                if ev["state"]=="unknown" and memory.attempted(ev["key"]):
                    counts["already_inspected_unknown"]+=1
                    break
                unknown |= ev["state"]=="unknown"
            else:
                if len(p)+2*int(unknown)>remaining:
                    counts["insufficient_budget"]+=1
                else:
                    kept.append(p)
        assert kept==plans
        current.update(counts)
        return plans,support

    frozen_candidates=w.candidates
    # Bind original function outside the temporary override used to observe the wrapped choose.
    instrumented=return_tap(w.choose,record)
    inspect.unwrap(instrumented).__globals__["candidates"]=captured_candidates

    # The proxy is installed only while the local controller resolves its function references.
    # All original module functions used from captured_candidates are preserved.
    assert w.candidates is frozen_candidates
    assert evaluate.read(HERE/"frozen_freeze.json")==official
    with patch.object(w,"choose",new=instrumented), patch.object(evaluate,"HERE",HERE), \
         patch.object(evaluate,"tasks",return_value=(house,cases)), \
         patch.object(blocked_inspection,"load_blocked_inspection",return_value=model):
        evaluate.run("frozen",suite,index)
    for name,_,_ in cases:
        dest=HERE/"private/frozen"/suite/house/name
        original=REF/"private/frozen"/suite/house/name
        assert evaluate.read(dest/"trace.json")==evaluate.read(original/"trace.json")
        assert evaluate.read(dest/"score.json")==evaluate.read(original/"score.json")
        if name in by_case or not (dest/"decisions.json").exists():
            evaluate.write(dest/"decisions.json",by_case.get(name,[]))
        expected=evaluate.read(dest/"score.json")["low"].get("recovery_attempted",0)
        assert len(evaluate.read(dest/"decisions.json"))==expected
    print("verified",suite,index,len(cases))


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("suite")
    parser.add_argument("index",type=int)
    args=parser.parse_args()
    evaluate_house(args.suite,args.index)
