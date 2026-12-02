"""Summarize completed door runs without private frames, coordinates, or trajectories."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def run_data(folder):
    receipt,=list(folder.glob("*/accepted.json"))
    r=read(receipt)
    p=receipt.with_name("branch.json")
    assert sha256(p.read_bytes()).hexdigest()==r["result_sha"]
    data=read(p)
    log=HERE.parent/"mapping_runtime/runs"/r["run_id"]/"agent/persistent_revisit.jsonl"
    rows=[json.loads(line) for line in log.read_bytes().splitlines()]
    return data,rows


def counts(events):
    return dict(actions=len(events),visible_steps=sum(r["in_view"]>0 for r in events),
                near_steps=sum(r["near"]>0 for r in events),joint_steps=sum(r["joint"]>0 for r in events),
                reports=sum(r["issued_report"] for r in events),outside_reports=sum(r["false_outside"] for r in events),
                new_instances=sum(r["new"] for r in events),new_with_pixels=sum(r["credited_with_pixels"] for r in events))


def summarize(arm):
    a,rows=run_data(HERE/"trials"/arm)
    b,_=run_data(HERE.parent/"instance_depth_revisit_20261201/trials/32/guarded_inputs")
    keys=("prefix_sha","initial_rgb_sha","history_claims","saved","mapped_observations","instance_ids",
          "source_match_sha","point_map","pose_available","focus_restored")
    differences=[k for k in keys if a["state"][k]!=b["state"][k]]
    assert a["cut"]==b["cut"] and len(a["events"])>=18
    steps={e["step"]:e["action"] for e in a["events"]}
    relevant=[r for r in rows if r.get("step") in steps and r["event"].startswith("door_")]
    hist=Counter(r["event"] for r in relevant)
    pairs={r["source_step"]:dict(spreads_m=r["spreads_m"],points=r["points"],
            separation_m=r["separation_m"]) for r in relevant if r["event"]=="door_mask_depth" and r["masks"]==2}
    matches=[dict(errors_m=r["errors_m"],verified_white=r["verified_white"],provisional_white=r.get("provisional_white",0)) for r in relevant
             if r["event"]=="door_cross_view_matched"]
    moves=sum(r["event"]=="door_jepa_view_action" and r["action"]==steps[r["step"]] for r in relevant)
    return dict(arm=arm,first_action=a["cut"]+1,paired_state_match=not differences,state_differences=differences,
                previous_18=counts(b["events"]) if not differences else None,first_18=counts(a["events"][:18]),
                whole_window=counts(a["events"]),events=dict(hist),verified_mask_pairs=list(pairs.values()),
                cross_view=matches[:10],jepa_actions_executed=moves)


if __name__=="__main__":
    print(json.dumps({arm:summarize(arm) for arm in sys.argv[1:]},indent=2))
