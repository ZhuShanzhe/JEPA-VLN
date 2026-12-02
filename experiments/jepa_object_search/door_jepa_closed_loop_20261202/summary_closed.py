"""Compare accepted branches from the same replay, without exporting raw logs."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "door_disambiguation_20261202"
sys.path.insert(0, str(PREVIOUS))
from summary_door import counts, read, run_data

STATE_FIELDS = (
    "prefix_sha", "initial_rgb_sha", "history_claims", "saved",
    "mapped_observations", "instance_ids", "source_match_sha", "point_map",
    "pose_available", "focus_restored",
)
ARMS = {
    "previous": PREVIOUS / "trials" / "remembered_views",
    "jepa": HERE / "trials" / "jepa_identity",
}


def analyze(folder):
    data, rows = run_data(folder)
    receipt, = folder.glob("*/accepted.json")
    actions = {row["step"]: row["action"] for row in data["events"]}
    logs = [row for row in rows if row.get("step") in actions and row["event"].startswith("door_")]
    events = data["events"]
    totals = counts(events)
    totals.update(
        repeated_report_actions=sum(r["issued_report"] and r["near"] > 0 and r["new"] == 0 for r in events),
        reports_with_new_instances=sum(r["issued_report"] and r["new"] > 0 for r in events),
        jepa_view_actions=sum(r["event"] == "door_jepa_view_action" and r["action"] == actions[r["step"]]
                              for r in logs),
        verified_provider_calls=read(receipt)["verified_provider_calls"],
    )
    errors = Counter(r.get("reason", "unknown") for r in logs
                     if r["event"] == "door_backend_error" or (r.get("reason") or "").startswith("jepa_live_backend_"))
    if errors:
        raise ValueError(f"Branch contains backend failures: {dict(errors)}")
    pairs = [{key: r[key] for key in (
        "reference_action", "current_action", "threshold", "scores", "map_gaps_m", "nominated",
        "reference_colors", "current_colors",
    ) if key in r} for r in logs if r["event"] == "door_jepa_identity_scores"]
    pending = Counter(r.get("reason", "unknown") for r in logs if r["event"] == "door_report_pending")
    terminal = Counter(r["event"] for r in logs)
    return data, dict(metrics=totals, events=dict(terminal), identity_pairs=pairs, report_holds=dict(pending))


if __name__ == "__main__":
    previous, before = analyze(ARMS["previous"])
    initial, first_attempt = analyze(ARMS["jepa"].with_name("jepa_identity_initial"))
    updated, after = analyze(ARMS["jepa"])
    assert previous["cut"] == initial["cut"] == updated["cut"]
    assert len(previous["events"]) == len(initial["events"]) == len(updated["events"]) == 28
    differences = [k for k in STATE_FIELDS if not previous["state"][k] == initial["state"][k] == updated["state"][k]]
    print(json.dumps(dict(first_action=updated["cut"] + 1, budget=28, same_restored_state=not differences,
                          state_differences=differences, previous=before, initial=first_attempt, jepa=after), indent=2))
