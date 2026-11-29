"""Paired acceptance across the archived controller, the joint ranker and revised deduplication."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/"blocked_eval_20261129/private/frozen"
JOINT=ROOT/"joint_eval_20261129/private/joint"
EVAL=ROOT/"revisit_pose_20261129"
REVISIT=EVAL/"private/joint"


def read(f):
    return json.loads(f.read_text())


def counts():
    return {k:Counter() for k in ("old","joint","revisit","joint_to_revisit","old_to_revisit")}


def record(stats,scores):
    for name,s in zip(("old","joint","revisit"),scores):
        for k in ("ever_clear_level","clear_after_recovery","actions","forward","bumps"):
            stats[name][k]+=int(s[k])
        stats[name][s["outcome"]]+=1
        stats[name]["groups"]+=1
    for label,score in (("old_to_revisit",scores[0]),("joint_to_revisit",scores[1])):
        stats[label][score["outcome"]+"->"+scores[2]["outcome"]]+=1


def compare():
    subset=ROOT/"joint_eval_20261129/private/prespecified.json"
    design=read(ROOT/"joint_eval_20261129/panel_design.json")
    assert hashlib.sha256(subset.read_bytes()).hexdigest()==design["prespecified_sha256"]
    ids=read(subset)
    sys.path.insert(0,str(ROOT/"joint_eval_20261129"))
    from joint_panel import pairs
    budgets={key:budget for key,source,budget in pairs()}
    groups=defaultdict(counts)
    hist=Counter()
    invariants=Counter()
    changed=Counter()
    getkeys=lambda p:{i.parent.relative_to(p) for i in p.glob("*/*/*/score.json")}
    base,fixed,actual=map(getkeys,(OLD,JOINT,REVISIT))
    assert len(base)==166 and base==fixed==actual
    for key in sorted(base):
        suite=key.parts[0]
        scores=[read(root/key/"score.json") for root in (OLD,JOINT,REVISIT)]
        traces=[read(root/key/"trace.json") for root in (OLD,JOINT,REVISIT)]
        old,joint,rev=scores
        start=old["low"].get("first_recovery_step")
        assert all(s["low"].get("first_recovery_step")==start for s in scores)
        budget=budgets[key]
        for r,trace in zip(scores,traces):
            assert len(trace["actions"])-1==r["actions"]<=budget
            assert trace["pitch_deg"][-1]==0 and r["up"]==r["down"]==trace["actions"].count(4)
            assert r["low"].get("probes_on_known_clear",0)==0
        fields=("actions","bumps","pitch_deg","posthoc_clear_level")
        if start is None:
            assert all(traces[0][f]==t[f] for t in traces[1:] for f in fields)
            assert old["outcome"]==joint["outcome"]==rev["outcome"]
            invariants["full_without_trigger"]+=1
        else:
            assert all(traces[0][f][:start+1]==t[f][:start+1] for t in traces[1:] for f in fields)
            invariants["prefix_through_first_trigger"]+=1
        rows=["all","suite_"+suite, "not_triggered" if start is None else "triggered"]
        if old["outcome"]=="correct":rows.append("old_57")
        if joint["outcome"]=="correct":rows.append("joint_53")
        if str(key) in ids:rows.extend(["seven",ids[str(key)]])
        if rev["outcome"]!=joint["outcome"]:
            changed["outcome_changes"]+=1
            desc="+" if rev["ever_clear_level"] else "-"
            desc+=" area in joint" if joint["ever_clear_level"] else " no area in joint"
            changed[joint["outcome"]+"->"+rev["outcome"]+"; revisit "+desc]+=1
        for r in rows: record(groups[r],scores)
        for k,v in rev["low"].items():
            if k!="first_recovery_step":
                hist[k]+=int(v)
    assert groups["seven"]["old"]["groups"]==7
    assert groups["old_57"]["old"]["correct"]==57 and groups["joint_53"]["joint"]["correct"]==53
    result=dict(groups=groups,invariants=invariants,changed_case_visibility=changed,revisit_counts=hist)
    (HERE/"paired.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    os.umask(0o077)
    compare()
