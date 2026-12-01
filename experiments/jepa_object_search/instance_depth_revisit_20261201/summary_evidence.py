"""Aggregate the audited official traces and accepted short-branch evidence tests."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"relocalization_revisit_20261201"
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
from summary import metric,read


def accepted(root,n,arm):
    receipt,=list((root/"trials"/str(n)/arm).glob("*/accepted.json"))
    return receipt.parent


def compare(n):
    previous=accepted(PRIOR,n,"visual")
    current=accepted(HERE,n,"guarded_inputs")
    before,left=metric(previous)
    after,right=metric(current)
    keys=("prefix_sha","initial_rgb_sha","history_claims","saved","mapped_observations",
          "instance_ids","source_match_sha","point_map","pose_available","focus_restored")
    mismatch=[k for k in keys if before["state"][k]!=after["state"][k]]
    assert before["cut"]==after["cut"] and before["budget"]==after["budget"]
    ref=read(current/"accepted.json")
    log=HERE.parent/"mapping_runtime/runs"/ref["run_id"]/"agent/persistent_revisit.jsonl"
    rows=[json.loads(line) for line in log.read_bytes().splitlines()]
    steps={e["step"] for e in after["events"]}
    rows=[row for row in rows if row["step"] in steps]
    ready=Counter(r["method"]+"/"+r["reason"] for r in rows if r["event"]=="source_depth_ready")
    rejected=Counter(r["method"]+"/"+r["reason"] for r in rows if r["event"]=="source_depth_rejected")
    return dict(task=after["task"],first_action=after["cut"]+1,budget=after["budget"],
                matched_restoration=not mismatch,restoration_mismatch=mismatch,
                previous=left if not mismatch else None,repaired=right,
                accepted_sources=dict(ready),rejected_sources=dict(rejected),
                zero_box_center_count=sum(r.get("center_support")==0 for r in rows),
                reports_held_for_missing_evidence=sum(r["event"]=="report_waiting_for_source_evidence" for r in rows),
                saved_independent_live_leads=sum(r["event"]=="independent_live_lead_saved" for r in rows),
                visual_reference_rejections=sum(r["event"]=="source_visual_rejected" for r in rows),
                queued_segmentation_restored=sum(r["event"]=="pick_segmentation_restored" for r in rows))


if __name__=="__main__":
    results=[compare(n) for n in (1,32)]
    print(json.dumps(dict(completed=len(results),matched=sum(r["matched_restoration"] for r in results),
                          results=results),indent=2))
