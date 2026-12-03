"""Compare two accepted continuations and trace actual native decisions and camera actions."""
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "native_cue_queue_20261203"


def read(path):
    return json.loads(path.read_bytes())


def load(stage):
    receipt, = (stage / "trials").glob("*/*/accepted.json")
    branch = receipt.with_name("branch.json")
    assert hashlib.sha256(branch.read_bytes()).hexdigest() == read(receipt)["result_sha"]
    ev = read(receipt.with_name("decision_evidence_private.json"))
    scores = read(stage / "official_result.json")
    record = read(branch)
    actions = read(receipt.with_name("executed_actions_private.json"))
    assert record["cut"] == 228 and record["budget"] == 28
    assert scores["actions_executed"] == len(record["events"]) == len(actions) - 228
    assert actions[228:] == [r["action"] for r in record["events"]]
    queries = Counter()
    final_choices = Counter()
    for d in ev["decisions"]:
        if isinstance(d.get("output"), dict):
            final_choices[d["output"].get("action", "unknown")] += 1
        for t in d.get("tools", []):
            request = t["request"]
            if request.get("name") == "commit_candidates":
                queries.update([str(r.get("verdict", "unknown")) for r in request.get("reviews", [])])
    motion = scores["JEPA_executed_motion"]
    assert len(motion) == scores["JEPA_actions_applied"]
    for r in motion:
        assert actions[r["action_number"]-1] == r["command"]
    counts = {
        "executed_actions": scores["actions_executed"],
        "supplementary_review_calls": scores["auxiliary_model_calls"],
        "new_native_observations": scores["new_native_observations"],
        "new_native_instances": scores["new_native_instances"],
        "native_review_requests_by_verdict": dict(queries),
        "native_decider_actions": dict(final_choices),
        "selected_routes": scores["JEPA_route_chosen"],
        "jepa_actions_executed": len(motion),
        "measured_nonzero_observation_moves": sum(r.get("displacement_m",0)>.001 or r.get("rotation_deg",0)>.1 for r in motion),
        "visible_and_within_report_distance": len(scores["B_visible_and_in_range"]),
        "reports_in_window": len(scores["official_reports"]),
        "new_correct": scores["correct_new"], "final_correct": scores["correct_final"],
        "third_door_B_credited": scores["B_new"], "success": scores["success"],
        "new_false_reports": scores["false_reports"], "new_repeated_reports": scores["repeated_reports"],
    }
    assert counts["final_correct"] == 2 + counts["new_correct"]
    return counts, record, actions


def compare():
    control, old_branch, old_actions = load(OLD)
    revised, new_branch, new_actions = load(HERE)
    assert old_branch["state"] == new_branch["state"]
    assert old_actions[:228] == new_actions[:228]
    split = next((i+1 for i,(a,b) in enumerate(zip(old_actions,new_actions)) if a!=b), None)
    return dict(same_restored_start=True, official_replay=True, cut=228, action_budget=28, starting_credit=2,
                required=3, first_different_action=split, previous=control, revised=revised)


if __name__ == "__main__":
    (HERE / "comparison.json").write_text(json.dumps(compare(),indent=2)+"\n",encoding="utf8")
