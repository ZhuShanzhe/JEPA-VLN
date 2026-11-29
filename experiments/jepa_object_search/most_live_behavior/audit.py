"""Join the five paid trials' native actions, JEPA interface decisions, and actual report outcomes."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
CAMPAIGN=RT/"pilots/most_live_revisit_20261129/comparison"
PANEL=RT/"pilots/jepa_round1_five_20261120/panel.json"


def read(f):
    return json.loads(f.read_bytes())


def lines(f):
    if not f.exists():return []
    with f.open("rb") as stream:
        return [json.loads(row) for row in stream if row.strip() and row.endswith(b"\n")]


def write(f,data):
    f.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    temp=f.with_suffix(".partial")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(f)


def score(result):
    e,=result["episodes"]
    return dict(correct=e["found_count"],required=e["required_target_count"],
                goal_complete=bool(e["success"]),approached=len(e["approached_target_ids"]),
                reports=len(e["report_events"]),repeated=e["repeat_report_count"],
                false_positive=e["false_positive_count"],actions=e["steps_taken"],
                official_capped_true_positive_count=e["true_positive_count"],
                actions_reporting_new_targets=sum(bool(x["new_targets"]) for x in e["report_events"]))


def analyse(ref,run,accepted=None,action_limit=None):
    steps=lines(run/"agent/action_trace.jsonl")
    decisions=lines(run/"agent/revisit_decisions.jsonl")
    if action_limit is not None:
        assert accepted is None and 0<=action_limit<=len(steps)
        steps=steps[:action_limit]
        decisions=[r for r in decisions if r["step"]<action_limit]
    # The base evaluator can invoke several native handlers on the same physical step.
    grouped=defaultdict(list)
    for d in decisions:grouped[d["step"]].append(d)
    if accepted:
        assert [t["step"] for t in steps]==list(range(len(steps)))
        assert all(d["step"]<len(steps) for d in decisions)
    stage=Counter(d["stage"] for d in decisions)
    reasons=Counter(d.get("reason") for d in decisions if d.get("reason"))
    captures=Counter(d.get("result") for d in decisions if d["stage"]=="capture")
    result=Counter()
    families=Counter()
    native_to_jepa=Counter()
    classified=[]
    for t in steps:
        n=t["step"]
        actual=t["actual_action"]["id"]
        entries=grouped[n]
        result["nav_with_instance"]+=int(t["agent_mode"]=="nav" and t["target_instance_id"] is not None)
        hit=t["last_motion_failed"] and t.get("previous_action",{}).get("id")==1
        result["nav_prior_forward_stalled"]+=int(hit and t["agent_mode"]=="nav" and t["target_instance_id"] is not None)
        result["local_hook_steps"]+=bool(entries)
        result["distinct_steps_native_report"]+=actual==6
        changes=[e for e in entries if e["stage"]=="worker" and e.get("action") is not None]
        terminals=[e for e in entries if e["stage"] in ("worker","native_fallback","native_priority")]
        final=terminals[-1] if terminals else None
        proposed=final.get("action") if final and final["stage"]=="worker" else None
        result["superseded_local_proposals"]+=len(changes)-int(proposed is not None)
        src=None
        if proposed is not None:
            assert proposed in (1,2,3)
            src=final.get("native")
            change=(src!=proposed)
            result["proposed_motion_steps"]+=1
            result["matching_executed_motion_steps"]+=int(proposed==actual)
            result["different_from_native_and_executed"]+=int(change and proposed==actual)
            result["same_as_native_and_executed"]+=int(not change and proposed==actual)
            result["overruled_by_outer_host_steps"]+=int(proposed!=actual)
            if proposed==actual:
                families[final["family"]]+=1
                native_to_jepa[str(src)+"->"+str(proposed)]+=1
        result["scoring_calls"]+=sum(bool(e.get("scored") or (e.get("reason")=="no_admitted_waypoint" and e.get("candidates",0)>0)) for e in entries)
        if final and final["stage"]=="native_priority":
            result["native_arrival_priority"]+=bool(final.get("arrived"))
            result["native_priority_without_instance"]+=not final.get("has_instance",True)
        classified.append(dict(step=n,mode=t["agent_mode"],target=t["target_instance_id"],hit=hit,
                               native=src,action=actual,local_proposal=proposed,events=entries))
    out=dict(original=score(read(Path(read(Path(ref))["result"]))),states=len(steps),
             counts=dict(result),hook_invocations=dict(stage),reasons=dict(reasons),
             capture_results=dict(captures),executed_waypoint_families=dict(families),
             native_to_executed_local=dict(native_to_jepa))
    if accepted:
        result_path=Path(accepted["result"])
        assert result_path.parent==run and hashlib.sha256(result_path.read_bytes()).hexdigest()==accepted["result_sha256"]
        result_doc=read(result_path)
        e,=result_doc["episodes"]
        assert e["steps_taken"]==len(steps)
        out["experimental"]=score(result_doc)
        reports=e["report_events"]
        assert [r["step"] for r in reports]==[t["step"] for t in steps if t["actual_action"]["id"]==6]
        for r in reports:
            assert all(d.get("action")!=6 for d in grouped[r["step"]])
            classified[r["step"]]["scored_report"]={"tp":r["is_true_positive"],"fp":r["is_false_positive"],
                "new_targets":len(r["new_targets"]),"near_targets":len(r["near_targets"]),"ne":r["report_ne"]}
        out["paired_route_difference_observed"]=out["counts"].get("different_from_native_and_executed",0)>0
    return out,classified


def snapshot():
    summary={}
    for row in read(PANEL)["rows"]:
        eid=row["episode_id"]
        ordinal=row["ordinal"]
        marker=CAMPAIGN/"accepted/second"/(eid+".json")
        accepted=read(marker) if marker.is_file() else None
        attempts=sorted((CAMPAIGN/"attempts/second"/eid).glob("*/started.json"),key=lambda p:p.stat().st_mtime)
        n_quarantined=sum((p.parent/"quarantined.json").exists() for p in attempts)
        if not attempts:
            summary[ordinal]={"state":"queued"}
            continue
        run=RT/"runs"/(accepted["run_id"] if accepted else read(attempts[-1])["run_id"])
        data,private=analyse(row["ref"],run,accepted)
        state="accepted" if accepted else ("quarantined" if (attempts[-1].parent/"quarantined.json").exists() else "running")
        summary[ordinal]=dict(state=state,quarantines=n_quarantined,**data)
        if accepted:
            write(HERE/"private"/str(ordinal)/"timeline.json",private)
    write(HERE/"status.json",summary)
    if all(s["state"]=="accepted" for s in summary.values()):
        write(HERE/"accepted.json",summary)
        return True
    return False


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    while True:
        complete=snapshot()
        if complete or not args.watch:break
        time.sleep(30)
