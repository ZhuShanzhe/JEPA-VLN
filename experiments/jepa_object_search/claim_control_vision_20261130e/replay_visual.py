"""Offline original-source and original-current RGB probes; official outcomes joined after inference."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2

from visual_gate import ROOT,ClaimControlVision
sys.path.insert(0,str(ROOT/"report_reverify_20261130c"))
from replay import Frames,RT,NATIVE,PANEL,ADAPTED,read

HERE=Path(__file__).resolve().parent
INTEGRATED=RT/"pilots/opening_verify_first2_20261130c/comparison/accepted/second"


def cases(group):
    panel=read(PANEL)["rows"]
    ids={a["episode_id"] for a in panel}
    homes={a["scene"] for a in panel}
    if group=="dev":return sorted(INTEGRATED.glob("*.json"))
    if group=="controls":return sorted([a for a in NATIVE.glob("*.json") if a.stem in ids]+list(ADAPTED.glob("*.json")))
    if group=="heldout":return sorted(a for a in NATIVE.glob("*.json") if a.stem.split("_ep")[0] not in homes)
    raise ValueError(group)


def evaluate(pf,policy):
    receipt=read(pf);loc=Path(receipt["result"])
    raw=loc.read_bytes();assert hashlib.sha256(raw).hexdigest()==receipt["result_sha256"]
    ep,=json.loads(raw)["episodes"];eid=ep["episode_id"]
    tr=ep["paper"]["agent_trace"]
    observations={o["observation_id"]:SimpleNamespace(**o) for o in tr["observations"]}
    claims={c["step"]:c for c in tr["final_memory"]["report_claims"]}
    frames=Frames(RT/"runs"/receipt["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames"))
    agent=SimpleNamespace(instance_store=SimpleNamespace(observations=observations),client=frames)
    saved={}
    for f in sorted((loc.parent/"agent/vlm_inputs").glob("*current_observation.jpg")):
        tail=f.name.partition("_step-")
        if tail[1]:saved.setdefault(int(tail[2].split("_")[0]),f)
    rows=[]
    policy.episode=object()  # another camera history may re-use an episode ID across arms
    for step,c in sorted(claims.items()):
        im=cv2.imread(str(saved[step])) if step in saved else None
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB) if im is not None else None
        node=SimpleNamespace(iid=c["instance_id"],observation_ids=c["observation_ids"])
        assert all(observations[o].step<=step for o in node.observation_ids)
        obs=SimpleNamespace(rgb=rgb,goal_text=ep["goal_text"],episode_id=eid,step_count=step)
        rows.append(dict(step=step,**policy.evaluate(agent,obs,node)))
    assert [r["step"] for r in rows]==[e["step"] for e in ep["report_events"]]
    for r,e in zip(rows,ep["report_events"]):
        r.update(fp=e["is_false_positive"],new=len(e["new_targets"]),dup=not e["new_targets"] and bool(e["near_targets"]))
    return dict(house=eid.split("_ep")[0],eid=eid,run=receipt["run_id"],rows=rows)


def summary(cases):
    rows=[r for c in cases for r in c["rows"]]
    def block(q):
        return dict(reports=len(q),correct_new=sum(r["new"]>0 for r in q),credited_instances=sum(r["new"] for r in q),
                    false_positive=sum(r["fp"] for r in q),repeat=sum(r["dup"] for r in q))
    return dict(episodes=len(cases),houses=len({c["house"] for c in cases}),total=block(rows),
        supported=block([r for r in rows if r["reason"]!="unsupported_goal_type"]),
        deferred=block([r for r in rows if r["decision"]=="reobserve"]),reasons=dict(Counter(r["reason"] for r in rows)))


if __name__=="__main__":
    os.umask(0o077)
    group=sys.argv[1];cv2.setNumThreads(1)
    files=cases(group)
    if group=="heldout":
        lock=HERE/"frozen.json"
        assert read(lock)["code_sha256"]==hashlib.sha256((HERE/"visual_gate.py").read_bytes()).hexdigest()
        assert read(lock)["receipt_list_sha256"]==hashlib.sha256("\n".join(p.name for p in files).encode()).hexdigest()
    policy=ClaimControlVision()
    result=[]
    try:
        for i,p in enumerate(files):
            result.append(evaluate(p,policy))
            if i%12==0:print(group,i+1,"/",len(files),flush=True)
    finally:policy.close()
    (HERE/("private_"+group+".json")).write_text(json.dumps(result))
    out=summary(result)
    if group=="dev":
        out["cases"]=[dict(events=[dict(step=r["step"],decision=r["decision"],reason=r["reason"],new=r["new"],fp=r["fp"]) for r in c["rows"]]) for c in result]
    (HERE/(group+".json")).write_text(json.dumps(out,indent=2))
    print(json.dumps(out))
