"""Export aggregate results from the accepted simulation and its independent replay."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def compile_summary():
    live = read(HERE / "live_native_route_result.json")
    receipt_path, = (HERE / "trials" / "native_route").glob("*/accepted.json")
    assert read(receipt_path)["result_sha"] == hashlib.sha256((receipt_path.parent / "branch.json").read_bytes()).hexdigest()
    previous = read(HERE.parent / "instance_view_prediction_20261202" / "stage_results.json")["panels"]["instance_mask_handoff"]
    freeze = read(HERE / "live_freeze.json")
    assert live["policy_state_matched_predecessor"] and live["budget"] == previous["steps"] == freeze["budget"]
    assert previous["cut"] == live["cut"] == freeze["cut"] and live["initial_credit"] == previous["initial_credit"]
    assert live["actions_executed"] == live["budget"] or live["terminal_request"]
    hashes = {}
    for filename in ("native_route_agent.py", "route_worker.py"):
        hashes[filename] = hashlib.sha256((HERE / filename).read_bytes()).hexdigest()
        assert hashes[filename] == freeze["files"][f"{HERE.name}/{filename}"]
    current = {
        "actions_executed": live["actions_executed"],
        "native_terminal_action": live["terminal_request"],
        "visible_in_range": len(live["B_visible_and_in_range"]),
        "reports": len(live["official_reports"]),
        "new_correct": live["correct_new"],
        "final_credit": live["correct_final"],
        "false_reports": live["false_reports"],
        "repeat_reports": live["repeated_reports"],
        "success": live["success"],
        "native_tool_calls": live["tools"],
        "new_native_observations": live["newly_recorded_observations"],
        "new_native_instances": live["newly_created_instances"],
        "route_choices": live["JEPA_route_chosen"],
        "route_actions_executed": live["JEPA_actions_applied"],
        "route_fallbacks": live["route_fallbacks"],
    }
    assert 0 <= current["new_correct"] <= current["final_credit"]
    assert current["final_credit"] == live["initial_credit"] + current["new_correct"]
    decisions = read(receipt_path.parent / "decision_evidence_private.json")["decisions"]
    selections = [t for d in decisions for t in d["tools"] if t["request"].get("name") == "pick_segment"]
    current["pick_requests"] = len(selections)
    current["picks_queued_on_request"] = sum((t["response"].get("result") or {}).get("queued") is True for t in selections)
    verified = [r for r in live["native_masks"] if r["requested"] and r.get("B_IoU") is not None]
    current["reconstructed_requested_masks"] = len(verified)
    current["requested_mask_target_iou"] = [r["B_IoU"] for r in verified]
    current["best_available_target_iou_per_frame"] = [r["best_B_IoU"] for r in live["offered_frames"]]
    current["requested_masks_processed_in_window"] = sum(r["executed"] for r in live["native_masks"] if r["requested"])
    visible = live["visible_B_actions"]
    current["visible_actions"] = len(visible)
    current["first_visible_action"] = min(visible) if visible else None
    current["last_visible_action"] = max(visible) if visible else None
    current["selection_request_actions"] = [d["step"] + 1 for d in decisions
                                             if any(t["request"].get("name") == "pick_segment" for t in d["tools"])]
    categories = read(HERE / "live_native_mask_categories.json")["selected"]
    current["selected_mask_categories"] = [
        dict(majority=r["dominant_category"], fraction=r["dominant_fraction"],
             overlaps_any_target=any(r["fractions_by_target_ordinal"])) for r in categories]
    old = dict(actions_executed=previous["steps"], visible_in_range=previous["visible_and_in_range"],
               reports=previous["reports"], new_correct=previous["official_new"], false_reports=previous["false_reports"],
               repeat_reports=previous["repeat_reports"], success=previous["success"],
               final_credit=previous["initial_credit"] + previous["official_new"])
    archive = read(HERE / "official_archived_control.json")["original_scores"]
    baseline = {key: archive[key] for key in ("steps_taken", "required_target_count", "target_report_count",
                                               "found_count", "false_positive_count", "success")}
    replay_sha = hashlib.sha256((HERE / "live_score.py").read_bytes()).hexdigest()
    return dict(same_start=True, official_replay=True, replay_sha256=replay_sha, budget=live["budget"], cut=live["cut"],
                required=3, initial_credit=live["initial_credit"], model=freeze["model"], source_sha256=hashes,
                historical_native_from_start=baseline, previous=old, native_selection=current)


if __name__ == "__main__":
    (HERE / "summary.json").write_text(json.dumps(compile_summary(), indent=2) + "\n", encoding="utf8")
