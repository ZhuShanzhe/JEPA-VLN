"""Run the frozen previous physical evaluator with the joint-route controller and its weights."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "blocked_eval_20261129"
ROUTE = ROOT / "joint_pose_20261129"
TRAIN = ROOT / "joint_train_20261129"
sys.path.insert(0,str(OLD))
import evaluate as physics
from evaluate import read, write, sha, tasks


def pairs():
    for suite in ("72","94"):
        for i in range(3):
            house, items = tasks(suite,i)
            for n, f, b in items:
                yield Path(suite)/house/n, f, b


def focused():
    # Old failures, counterfactual endpoints, and old candidate labels only. No new-policy outputs.
    decisions = ROOT / "scope_decisions_20261129/private/frozen"
    witness = ROOT / "scope_witness_20261129"
    membership = {}
    for folder in sorted(decisions.glob("*/*/*")):
        if not (folder/"score.json").is_file():
            continue
        r=read(folder/"score.json")
        if r["ever_clear_level"] or r["outcome"]!="unreported":
            continue
        key=folder.relative_to(decisions)
        filename=key.parent/(key.name+".json")
        turns=read(witness/"private_turns"/filename)["turn_steps"]
        strict=read(witness/"private"/filename)["strict"]
        pools=read(folder/"pools_all.json") if (folder/"pools_all.json").exists() else []
        low=r["low"]
        if low.get("recovery_reached") and turns is None and strict:
            assert not any(p["chosen_seen"] for p in pools)
            membership[str(key)]=("seen_candidate" if any(p["any_seen"] for p in pools)
                                  else "missing_candidate")
        elif not low.get("recovery_waypoints") and turns:
            membership[str(key)]="turn"
    assert Counter(membership.values())=={"seen_candidate":4,"missing_candidate":2,"turn":1}
    return membership


def register():
    old=read(OLD/"frozen_freeze.json")
    ids=focused()
    hashes={s:hashlib.sha256() for s in ("72","94")}
    scores=hashlib.sha256()
    total=Counter()
    previous=Counter()
    for key,src,b in pairs():
        suite,house,n=key.parts
        hashes[suite].update(f"{house}/{n}/{b}:".encode())
        hashes[suite].update(hashlib.sha256(src.read_bytes()).digest())
        f=OLD/"private/frozen"/key/"score.json"
        scores.update(f.read_bytes())
        previous[read(f)["outcome"]]+=1
        total[suite]+=1
    assert total=={"72":72,"94":94} and previous=={"correct":57,"false":14,"unreported":95}
    task_hashes={s:h.hexdigest() for s,h in hashes.items()}
    assert task_hashes==old["task_fingerprints"]
    private=HERE/"private"
    private.mkdir(exist_ok=True)
    out=private/"prespecified.json"
    if out.exists():
        assert read(out)==ids
    else:
        write(out,ids)
    result=dict(groups=total, prior=previous, seven=Counter(ids.values()),
                prespecified_sha256=sha(out), task_hashes=task_hashes,
                previous_scores_sha256=scores.hexdigest())
    reg=HERE/"panel_design.json"
    if reg.exists():
        assert read(reg)==result
    else:
        write(reg,result)
    return result


def freeze():
    register()
    files=[HERE/"joint_panel.py",HERE/"compare.py",HERE/"panel_design.json",
           OLD/"evaluate.py",OLD/"frozen_freeze.json",ROOT/"low_eval_20261129/low_panel.py"]
    files.extend(ROUTE/f for f in ("blocked_inspection.py","joint_features.py","joint_waypoint.py"))
    files.extend(TRAIN/f for f in ("joint_ranker.py","private_joint.pt"))
    old = read(OLD/"frozen_freeze.json")["source"]
    old.update({f:h for f,h in read(ROOT/"low_eval_20261129/final_panel_design.json")["sha256"].items()
                if not f.startswith("tasks_")})
    for f,h in old.items():
        assert sha(ROOT/f)==h,f
    data=dict(arm="joint",source={**old,**{str(f.relative_to(ROOT)):sha(f) for f in files}})
    name=HERE/"joint_freeze.json"
    if name.exists():
        assert read(name)==data
    else:
        write(name,data)
    return data


def run(suite,index):
    sys.path[:0]=[str(ROUTE),str(TRAIN)]
    import blocked_inspection
    assert Path(blocked_inspection.__file__).resolve().parent == ROUTE
    physics.HERE=HERE
    physics.load_trained=blocked_inspection.load_blocked_inspection
    physics.run("joint", suite, index)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=["register","freeze","run"])
    p.add_argument("--suite",choices=["72","94"])
    p.add_argument("--index",type=int,choices=[0,1,2])
    a=p.parse_args()
    if a.cmd=="register": register()
    if a.cmd=="freeze": freeze()
    if a.cmd=="run": run(a.suite,a.index)
