"""Compare the focused second-view arm to the accepted uncapped run."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("door_color_revisit_20261202","door_jepa_closed_loop_20261202")]
from summary_closed import STATE_FIELDS, analyze, run_data
from summary_color import summarize_trace

PREVIOUS = HERE.parent / "door_box_area_20261202/trials/uncapped"
TRIAL = HERE / "trials/second_view"


def summarize():
    prior, previous = analyze(PREVIOUS)
    new, outcome = analyze(TRIAL)
    assert prior["cut"] == new["cut"] == 11 and len(prior["events"]) == len(new["events"]) == 28
    different = [k for k in STATE_FIELDS if prior["state"][k] != new["state"][k]]
    trace = summarize_trace(TRIAL, new)
    _, rows = run_data(TRIAL)
    trace["seeds"] = [dict(action_number=r["step"]+1, source_action=r["source_action"],
                           box_fraction=r["box_fraction"]) for r in rows if r["event"]=="door_second_view_seed"]
    trace["actual_reports"] = [dict(action_number=r["step"]+1,jepa_verified=r["jepa_verified"])
                               for r in rows if r["event"]=="door_positive_report_emitted"]
    chosen = {r["step"]: r["action"] for r in new["events"]}
    if trace["seeds"]:
        start = trace["seeds"][0]["action_number"]-1
        trace["targeted_view_actions"] = [
            dict(action_number=r["step"]+1, remaining=r["remaining"], method=r["reason"])
            for r in rows if r["event"]=="door_jepa_view_action" and r["step"]>=start
            and chosen[r["step"]]==r["action"]]
    return dict(first_action=12, budget=28, state_differences=different, same_restored_state=not different,
                previous=previous["metrics"], second_view=outcome, trace=trace)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
