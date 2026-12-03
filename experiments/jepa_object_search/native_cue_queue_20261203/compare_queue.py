"""Compare a verified native-route baseline and cue-queue continuation at the same restored start."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "native_selection_route_20261203"


def read(path):
    return json.loads(path.read_bytes())


def receipt(stage):
    path, = (stage / "trials").glob("*/*/accepted.json")
    branch = path.with_name("branch.json")
    assert hashlib.sha256(branch.read_bytes()).hexdigest() == read(path)["result_sha"]
    return read(branch)


def aggregate():
    before = receipt(PREVIOUS)
    now = receipt(HERE)
    assert before["state"] == now["state"] and before["cut"] == now["cut"] == 228
    assert before["budget"] == now["budget"] == 28
    original = read(PREVIOUS / "summary.json")["native_selection"]
    prior_exposure = read(HERE / "reference_exposure.json")
    official = read(HERE / "official_result.json")
    assert official["actions_executed"] == len(now["events"])
    assert official["actions_executed"] == 28 or official["native_end"]
    assert official["initial_credit"] == 2 and official["correct_final"] == 2 + official["correct_new"]
    assert original["visible_actions"] == prior_exposure["visible_actions_previous_definition"]
    previous = {
        "actions": original["actions_executed"], "visible_and_within_range": original["visible_in_range"],
        "target_peak_image_fraction": prior_exposure["max_target_fraction"],
        "frames_at_least_one_percent": prior_exposure["views_at_least_one_percent"],
        "observations_added": original["new_native_observations"], "instances_added": original["new_native_instances"],
        "route_choices": original["route_choices"], "route_moves_executed": original["route_actions_executed"],
        "reports": original["reports"], "correct_new": original["new_correct"], "final_correct": original["final_credit"],
        "false_reports": original["false_reports"], "duplicate_reports": original["repeat_reports"],
        "success": original["success"],
    }
    after = {
        "actions": official["actions_executed"], "visible_and_within_range": len(official["B_visible_and_in_range"]),
        "target_peak_image_fraction": official["B_max_image_fraction"], "frames_at_least_one_percent": official["B_at_least_one_percent"],
        "observations_added": official["new_native_observations"], "instances_added": official["new_native_instances"],
        "route_choices": official["JEPA_route_chosen"], "route_moves_executed": official["JEPA_actions_applied"],
        "reports": len(official["official_reports"]), "correct_new": official["correct_new"], "final_correct": official["correct_final"],
        "false_reports": official["false_reports"], "duplicate_reports": official["repeated_reports"],
        "success": official["success"],
    }
    return {"same_restored_start": True, "official_replay": True, "cut": 228, "action_budget": 28,
            "initial_correct": 2, "required": 3, "route_control": previous, "cue_queue": after,
            "target_B_new_official_credit": official["B_new"], "cue_event_counts": official["auxiliary_events"],
            "observation_route_fallbacks": official["route_fallbacks"]}


if __name__ == "__main__":
    (HERE / "comparison.json").write_text(json.dumps(aggregate(), indent=2) + "\n", encoding="utf8")
