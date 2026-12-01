"""Certify the issued 300-action sequence using only after-action evaluator artifacts."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re


def require(ok, msg):
    if not ok:
        raise ValueError("fixed-budget " + msg)


def certify(output, doc, eid):
    ep, = doc["episodes"]
    require(ep["episode_id"]==eid and ep["target_mode"]=="many" and ep["action_protocol"]=="goat","wrong task")
    require(ep["episode_timeout_seconds"] is None and ep["steps_taken"]==ep["max_steps_budget"]==300,
            "timeout, truncation, or insufficient real steps")
    require(ep.get("failure_reason") in (None,"max_steps"),"unexpected environment termination")
    trace=[json.loads(s) for s in (output/"agent/action_trace.jsonl").read_bytes().splitlines()]
    require(len(trace)==300 and all(t["episode"]==eid and t["step"]==i for i,t in enumerate(trace)),
            "agent steps duplicated, missing, or out of order")
    actual=[t["actual_action"]["id"] for t in trace]
    issued={}
    def add(step,act):
        require(0<=step<300 and step not in issued,"duplicated or out-of-range evaluator action")
        issued[step]=act
    log=(output/"evaluator.log").read_text(errors="replace")
    pattern=r"^\[Position\] episode="+re.escape(eid)+r" step=(\d+) action=(\d+) position="
    for st,aid in re.findall(pattern,log,re.M):
        add(int(st)-1,int(aid))
    for report in ep["report_events"]:
        add(report["step"],6)
    if ep["finish_step"] is not None:
        require(ep["finish_step"]==299 and actual[-1] in (0,9),"premature finish")
        add(ep["finish_step"],actual[-1])
    require(set(issued)==set(range(300)) and actual==[issued[i] for i in range(300)],"agent/evaluator action mismatch")
    require(ep["finish_count"]==sum(x in (0,9) for x in actual),"finish count inconsistent")
    require(ep["stop_count"]==sum(x==6 for x in actual),"report count inconsistent")
    unique=sorted(set(ep["reached_targets"]))
    require(ep["found_count"]==len(unique),"unique official instance count inconsistent")
    require(bool(ep["success"])==(len(unique)>=ep["required_target_count"]),"native many quota mismatch")
    steps=ep.get("paper",{}).get("steps")
    require(isinstance(steps,list) and len(steps)==300,"official per-step trace missing")
    require(all(row.get("step")==i and row.get("action")==actual[i] for i,row in enumerate(steps)),
            "official per-step receipt mismatch")
    path=output/"agent/fixed_budget.jsonl"
    events=[json.loads(x) for x in path.read_bytes().splitlines()] if path.exists() else []
    return {"real_issued_actions":300,"reconciled_native_and_agent_trace":True,
            "action_sequence_sha256":hashlib.sha256(bytes(actual)).hexdigest(),
            "official_required_count":ep["required_target_count"],"goal_met_by_300":bool(ep["success"]),
            "first_goal_step_0based":ep["all_required_found_step"],"last_action":actual[-1],
            "fixed_policy_events":dict(Counter(x.get("event","missing_event_field") for x in events))}
