"""Summarize the budget-matched ablation without exporting private frame data."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("door_color_revisit_20261202", "door_jepa_closed_loop_20261202")]
from summary_closed import STATE_FIELDS, analyze, run_data
from summary_color import summarize_trace

CAPPED = HERE.parent / "door_positive_report_20261202/trials/report_12"
UNCAPPED = HERE / "trials/uncapped"


def summarize():
    before, capped = analyze(CAPPED)
    after, uncapped = analyze(UNCAPPED)
    assert before["cut"] == after["cut"] == 11
    assert len(before["events"]) == len(after["events"]) == 28
    differences = [k for k in STATE_FIELDS if before["state"][k] != after["state"][k]]
    trace = summarize_trace(UNCAPPED, after)
    _, rows = run_data(UNCAPPED)
    areas = {}
    for row in rows:
        if row["event"] == "door_mask_depth":
            for left, top, right, bottom in row["regions"]:
                area = (right-left)*(bottom-top)/518**2
                if area > .42:
                    areas[row["source_step"] + 1] = max(areas.get(row["source_step"] + 1, 0.), round(area, 4))
    trace["frames_with_large_depth_supported_box"] = [dict(action_number=step, box_fraction=area) for step, area in sorted(areas.items())]
    return dict(first_action=12, budget=28, same_restored_state=not differences, state_differences=differences,
                same_actions=[row["action"] for row in before["events"]]==[row["action"] for row in after["events"]],
                capped=capped["metrics"], uncapped=uncapped, trace=trace)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
