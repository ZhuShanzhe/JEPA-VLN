"""Summarize the new receipt path and its matched breakpoint comparison."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "door_color_revisit_20261202"))
from summary_color import ARCHIVED_TRIAL, STATE_FIELDS, analyze, run_data, summarize_trace
from summary_door import read

TRIAL = HERE / "trials" / "archived_conflict"


def decisions(folder):
    receipt, = folder.glob("*/accepted.json")
    log = ROOT / "mapping_runtime/runs" / read(receipt)["run_id"] / "agent/vlm_calls.jsonl"
    return [row for row in map(json.loads, log.read_bytes().splitlines())
            if row["kind"] == "door_native_duplicate_review"]


def summarize():
    before, benchmark = analyze(ARCHIVED_TRIAL)
    now, result = analyze(TRIAL)
    assert before["cut"] == now["cut"] == 163
    assert len(before["events"]) == len(now["events"]) == 28
    state_differences = [k for k in STATE_FIELDS if before["state"][k] != now["state"][k]]
    event_steps = {row["step"] for row in now["events"]}
    _, logs = run_data(TRIAL)
    review_events = [r for r in logs if r.get("step") in event_steps and r["event"].startswith("door_duplicate")]
    trace = summarize_trace(TRIAL, now)
    trace["duplicate_receipts"] = [
        dict(action_number=r["step"]+1, **{key:r[key] for key in (
            "event", "reason", "previously_reported", "verdict", "neighbors", "compared", "complete",
        ) if key in r}) for r in review_events]
    trace["provider_reviews"] = [
        dict(action_number=r["context"]["step"]+1, completed=r["ok"], image_count=len(r["images"]))
        for r in decisions(TRIAL)]
    return dict(first_action=164, budget=28, same_restored_state=not state_differences,
                state_differences=state_differences, before=benchmark["metrics"], fixed=result,
                trace=trace)


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
