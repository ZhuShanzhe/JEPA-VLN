"""Compare paired suffixes only after restoration and the paid provider are verified."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
NAMES={1:"时钟",14:"画作",21:"镜子",32:"白门",39:"灯具"}


def read(path):
    return json.loads(path.read_bytes())


def metric(folder):
    ref=read(folder/"accepted.json")
    path=folder/"branch.json"
    assert sha256(path.read_bytes()).hexdigest()==ref["result_sha"]
    doc=read(path)
    events=doc["events"]
    assert len(events)==doc["budget"]
    assert all(e["step"]==doc["cut"]+i for i,e in enumerate(events))
    trace=HERE.parent/"mapping_runtime/runs"/ref["run_id"]/"agent/persistent_revisit.jsonl"
    traces=[json.loads(line) for line in trace.read_bytes().splitlines()] if trace.is_file() else []
    times={x["step"]:x["action"] for x in events}
    acted=[row for row in traces if row["event"]=="recommended_action"
           and row["step"] in times and times[row["step"]]==row["action"]]
    return doc,dict(
        actions=len(events),
        first_joint=next((i+1 for i,e in enumerate(events) if e["joint"]),None),
        joint_steps=sum(e["joint"]>0 for e in events),
        visible_steps=sum(e["in_view"]>0 for e in events),
        near_steps=sum(e["near"]>0 for e in events),
        new_instances=sum(e["new"] for e in events),
        new_with_pixel_evidence=sum(e["credited_with_pixels"] for e in events),
        report_actions=sum(e["issued_report"] for e in events),
        out_of_range=sum(e["false_outside"] for e in events),
        actual_upper_decisions=doc["gpt_decisions"],
        verified_provider_calls=ref["verified_provider_calls"],
        executed_revisit_actions=dict(Counter(row["stage"] for row in acted)),
        revisit_blocked=dict(Counter(row["stage"]+"/"+row["reason"] for row in traces
                                     if row["step"] in times and row["event"]=="blocked")),
        report_contradictions=sum(row["event"]=="report_evidence" and bool(row.get("contradiction"))
                                  for row in traces if row["step"] in times),
        unregistered_hints=sum(row["event"]=="unregistered_visual_cue" and row["step"] in times for row in traces),
    )


def summarize():
    results={}
    for n,label in NAMES.items():
        paths={}
        for arm in ("old","new"):
            receipts=list((HERE/"trials"/str(n)/arm).glob("*/accepted.json"))
            assert len(receipts)<=1
            if receipts:paths[arm]=receipts[0].parent
        if len(paths)!=2:
            continue
        a,left=metric(paths["old"])
        b,right=metric(paths["new"])
        assert a["arm"]=="old" and b["arm"]=="new" and a["cut"]==b["cut"] and a["budget"]==b["budget"]
        required=("prefix_sha","initial_rgb_sha","history_claims","saved","mapped_observations",
                  "instance_ids","source_match_sha","point_map","pose_available","focus_restored")
        if any(a["state"][key]!=b["state"][key] for key in required):
            results[label]=dict(compared=False,restore_disagreement=[key for key in required if a["state"][key]!=b["state"][key]])
            continue
        results[label]=dict(compared=True,absolute_branch_action=a["cut"]+1,budget=a["budget"],
                            restored_registered_instances=a["state"]["mapped_instances"],
                            old=left,new=right)
    return dict(paired=sum(r["compared"] for r in results.values()),selected=len(NAMES),results=results)


if __name__=="__main__":
    res=summarize()
    if "--final" in sys.argv:
        assert res["paired"]==res["selected"],"all comparable pairs are required for final metrics"
    print(json.dumps(res,ensure_ascii=False,indent=2))
