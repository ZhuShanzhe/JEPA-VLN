"""Verify both receipts and compare the restored-state-matched breakpoint runs."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/"revisit_breakpoints_20261201"
sys.path.insert(0,str(PREVIOUS))
from summary import metric,read


def accepted(root,ordinal,arm):
    receipt,=list((root/"trials"/str(ordinal)/arm).glob("*/accepted.json"))
    return receipt.parent


def compare(ordinal):
    repaired=accepted(HERE,ordinal,"visual")
    after,right=metric(repaired)
    keys=("prefix_sha","initial_rgb_sha","history_claims","saved","mapped_observations",
          "instance_ids","source_match_sha","point_map","pose_available","focus_restored")
    candidates=[("archived",accepted(PREVIOUS,ordinal,"new"))]
    if ordinal==32:
        candidates.append(("reconstructed_control",accepted(HERE,ordinal,"previous")))
    control=None
    mismatch={}
    for label,folder in candidates:
        before,left=metric(folder)
        assert before["cut"]==after["cut"] and before["budget"]==after["budget"]
        fields=[k for k in keys if before["state"][k]!=after["state"][k]]
        if fields:
            mismatch[label]=fields
        elif control is None:
            control=(label,left)
    receipt=read(repaired/"accepted.json")
    trace=HERE.parent/"mapping_runtime/runs"/receipt["run_id"]/"agent/persistent_revisit.jsonl"
    rows=[json.loads(line) for line in trace.read_bytes().splitlines()]
    events={e["step"]:e for e in after["events"]}
    stages=Counter(r["event"] for r in rows if r["step"] in events and r["event"] in
                   ("localization_retry","localization_recovered","capture_unresolved",
                    "waypoint_resumed","waypoint_invalidated","inspection_deferred"))
    recovered=Counter(r["method"] for r in rows if r["step"] in events and r["event"]=="localization_recovered")
    completed=sum(r["step"] in events and r["event"]=="blocked" and r.get("reason")=="observation_pose_reached"
                  for r in rows)
    return dict(task=after["task"], first_action=after["cut"]+1, budget=after["budget"],
                matched_restoration=control is not None, comparison_control=control[0] if control else None,
                previous=control[1] if control else None, unmatched_restorations=mismatch, repaired=right,
                recovery_events=dict(stages), successful_recovery_methods=dict(recovered),
                reached_selected_observation_pose=completed)


if __name__=="__main__":
    results=[compare(n) for n in (1,32)]
    assert all(r["successful_recovery_methods"] for r in results),"both cases must show recovered visual positioning"
    print(json.dumps(dict(paired=sum(r["matched_restoration"] for r in results),results=results),
                     ensure_ascii=False,indent=2))
