"""Read the three accepted results per task and export paired counts without paths, views or positions."""
import argparse
import json
from pathlib import Path

from compare_actions import analyze, load_receipt, read


def summarize_episode(ep):
    reached=set(ep["reached_targets"])
    if len(reached)!=ep["found_count"]:
        raise ValueError("Scorer counts disagree about distinct instances")
    if ep["max_steps_budget"]!=300 or not 0 < ep["steps_taken"] <= ep["max_steps_budget"]:
        raise ValueError("Unexpected episode budget")
    return {
        "required": ep["required_target_count"],
        "distinct": len(reached),
        "complete": bool(ep["success"]),
        "steps": ep["steps_taken"],
        "report_events": len(ep["report_events"]),
        "official_false_positive": ep["false_positive_count"],
        "official_repeat_report": ep["repeat_report_count"],
    }


def paired_counts(reference, experimental):
    old=set(reference["reached_targets"])
    new=set(experimental["reached_targets"])
    return {"retained":len(old & new),"new":len(new-old),"lost":len(old-new)}


def offered_openings(ep):
    decisions=ep["paper"]["agent_trace"]["decisions"]
    return len({event["step"] for event in decisions
                if (event.get("world_state",{}).get("remembered_opening_options") or {}).get("options")})


def accepted(path, eid, pinned=None):
    receipt=read(path)
    if receipt["episode_id"]!=eid or (pinned and receipt["result_sha256"]!=pinned):
        raise ValueError("Result differs from frozen input")
    episode, logs=load_receipt(path)
    if episode["episode_id"]!=eid:
        raise ValueError("Receipt and episode differ")
    return episode, logs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("pilots",type=Path,help="Private mapping-runtime pilots directory")
    args=parser.parse_args()
    panel=args.pilots/"jepa_round1_five_20261120/panel.json"
    rows=read(panel)["rows"]
    out={}
    for ordinal,label,quota in ((1,"clock",2),(21,"mirror",3)):
        row,=[r for r in rows if r["ordinal"]==ordinal]
        eid=row["episode_id"]
        native,_=accepted(Path(row["ref"]),eid,row["result_sha256"])
        previous,_=accepted(args.pilots/"most_live_revisit_20261129/comparison/accepted/second"/(eid+".json"),eid)
        current,logs=accepted(args.pilots/"opening_verify_first2_20261130c/comparison/accepted/second"/(eid+".json"),eid)
        if any(ep["required_target_count"]!=quota for ep in (native,previous,current)):
            raise ValueError("Mismatched task quota")
        out[label]={
            "native":summarize_episode(native),"previous":summarize_episode(previous),"current":summarize_episode(current),
            "native_to_current_instances":paired_counts(native,current),
            "previous_to_current_instances":paired_counts(previous,current),
            "native_to_current_actions":analyze(native,current,logs),
            "previous_to_current_actions":analyze(previous,current,logs),
            "current_decision_steps_offering_openings":offered_openings(current),
        }
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
