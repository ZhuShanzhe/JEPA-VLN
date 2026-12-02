"""Read provider-accepted logs without exporting raw scene evidence."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_jepa_closed_loop_20261202"))
from summary_closed import analyze, run_data


def summarize(first_action, budget=28):
    arm = f"report_{first_action}" if budget == 28 else f"report_{first_action}_one"
    folder = HERE / "trials" / arm
    run, result = analyze(folder)
    assert run["cut"] == first_action - 1 and len(run["events"]) == budget
    _, logs = run_data(folder)
    emitted = {row["step"]: row for row in logs if row["event"] == "door_positive_report_emitted"}
    reports = []
    for row in run["events"]:
        if row["issued_report"]:
            step = row["step"]
            assert step in emitted, "report missing its policy provenance"
            reports.append(dict(action_number=step + 1, jepa_verified=emitted[step]["jepa_verified"],
                                credited=row["new"], credited_with_visible_pixels=row["credited_with_pixels"],
                                outside_range=row["false_outside"]))
    return dict(first_action=first_action, budget=budget, restored_history_claims=run["state"]["history_claims"],
                restored_registered_instances=len(run["state"]["instance_ids"]), result=result, reports=reports)


if __name__ == "__main__":
    print(json.dumps(summarize(*map(int, sys.argv[1:])), indent=2))
