"""Summarize comparable closed-loop results and the synchronized color-review trace."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_jepa_closed_loop_20261202"))
from summary_closed import ARMS, STATE_FIELDS, analyze, run_data

TRIAL = HERE / "trials" / "color_revisit"
GLOBAL_TRIAL = TRIAL.with_name("global_alignment")
ARCHIVED_TRIAL = TRIAL.with_name("archived_conflict")


def note(row, *keys):
    return dict(action_number=row["step"]+1, **{key: row[key] for key in keys})


def summarize_trace(folder, current):
    _, rows = run_data(folder)
    step_ids = {row["step"] for row in current["events"]}
    rows = [row for row in rows if row.get("step") in step_ids]
    captured = Counter(row["method"] for row in rows if row["event"] == "door_sync_ready")
    unsynchronized = Counter(row["reason"] for row in rows if row["event"] == "door_sync_wait")
    holds = Counter(row["reason"] for row in rows if row["event"] == "door_color_review_hold")
    trace = {
        "archived_conflict_replies": sum(row["event"] == "door_archived_color_reply_used" for row in rows),
        "conflicts_saved": [note(row, "score", "reference_action", "current_action") for row in rows
                            if row["event"] == "door_color_conflict_saved"],
        "successful_frame_bindings": dict(captured),
        "sync_failures": dict(unsynchronized),
        "review_holds": dict(holds),
        "color_rechecks": [note(row, "verdict", "source_action", "depth_points", "depth_spread_m") for row in rows
                           if row["event"] == "door_color_rechecked"],
        "native_registration": [note(row, "registered", "duplicates", "depth_errors") for row in rows
                                if row["event"] == "door_pair_native_commit"],
        "native_report_gate": [note(row, "distance_m") for row in rows if row["event"] == "door_live_report_gate_passed"],
        "emitted_reports": [note(row, "near", "joint", "new", "credited_with_pixels", "false_outside")
                            for row in current["events"] if row["issued_report"]],
    }
    return trace


def summarize():
    prior, comparison = analyze(ARMS["jepa"])
    global_trial, global_alignment = analyze(GLOBAL_TRIAL)
    current, outcome = analyze(TRIAL)
    archived, replay_trial = analyze(ARCHIVED_TRIAL)
    runs = (prior, global_trial, current, archived)
    assert all(run["cut"] == 163 and len(run["events"]) == 28 for run in runs)
    differences = [key for key in STATE_FIELDS if any(current["state"][key] != run["state"][key] for run in runs)]
    return dict(first_action=164, budget=28, same_restored_state=not differences,
                state_differences=differences, previous=comparison, global_alignment=global_alignment,
                color_revisit=outcome, trace=summarize_trace(TRIAL,current),
                archived_conflict=replay_trial, archived_trace=summarize_trace(ARCHIVED_TRIAL,archived))


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
