"""Paired physical action prefixes and coverage from accepted MOST evaluations only."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def load_receipt(path):
    receipt=read(path)
    result=Path(receipt["result"])
    expected=receipt.get("result_sha256")
    if not expected or hashlib.sha256(result.read_bytes()).hexdigest()!=expected:
        raise ValueError("Result digest mismatch")
    ep,=read(result)["episodes"]
    if ep["episode_id"]!=receipt["episode_id"] or ep["timed_out"] or ep["steps_taken"] != len(ep["paper"]["steps"]):
        raise ValueError("Incomplete technical run")
    return ep,result.parent/"agent"


def lines(path):
    return [json.loads(v) for v in path.read_bytes().splitlines() if v.strip()] if path.exists() else []


def analyze(old,new,agent):
    if old["episode_id"]!=new["episode_id"] or old["scene_id"]!=new["scene_id"]:
        raise ValueError("Different starts")
    before=old["paper"]["steps"]
    after=new["paper"]["steps"]
    assert math.dist(before[0]["position_before"],after[0]["position_before"])<.01
    fork=next((a["step"] for a,b in zip(after,before) if a["action"]!=b["action"]),None)
    review=lines(agent/"report_reverify.jsonl")
    pending=[v["step"] for v in review if v["status"]=="awaiting_evidence"]
    branches=lines(agent/"actual_branches.jsonl")
    proposals=[v["step"] for v in branches if v["stage"]=="opening_activation" and v["active"]]
    actions=[v for v in branches if v["stage"]=="verification_view"]
    def cells(steps):
        return {(math.floor(s["position_before"][0]*2),math.floor(s["position_before"][2]*2)) for s in steps}
    def timing(steps):
        return {"first":min(steps,default=None),"events":len(set(steps))}
    hist=cells(before)
    actual=cells(after)
    notes={"first_different_action":fork,"steps_previous":len(before),"steps_current":len(after),
           "old_half_meter_cells":len(hist),"current_half_meter_cells":len(actual),
           "gained_cells":len(actual-hist),"lost_cells":len(hist-actual),
           "pending_report":timing(pending),"remembered_opening_activated":timing(proposals),
           "view_hook":timing([v["step"] for v in actions]),
           "view_hook_emitted":timing([v["step"] for v in actions if v["action"] in (1,2,3)])}
    if pending:
        first=min(pending)
        earlier=cells([a for a in after if a["step"]<=first])
        later=[a for a in after if a["step"]>first]
        notes.update(actions_after_first_pending=len(later),fresh_cells_after_first_pending=len(cells(later)-earlier))
    return notes


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("previous",type=Path)
    p.add_argument("current",type=Path)
    a=p.parse_args()
    before,_=load_receipt(a.previous)
    after,logs=load_receipt(a.current)
    print(json.dumps(analyze(before,after,logs),indent=2))
