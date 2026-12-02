"""Aggregate the live scan test while preserving native evaluator accounting."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/d) for d in ("door_jepa_closed_loop_20261202","door_color_revisit_20261202")]
from summary_closed import STATE_FIELDS, analyze, run_data
from summary_color import summarize_trace


def summarize(arm):
    ref,_=analyze(ROOT/"door_second_view_20261202/trials/second_view")
    folder=HERE/"trials"/arm
    observed,results=analyze(folder)
    _, logs=run_data(folder)
    assert observed["cut"]==ref["cut"]==11 and len(observed["events"])==47
    checks=[k for k in STATE_FIELDS if ref["state"][k]!=observed["state"][k]]
    action={r["step"]:r["action"] for r in observed["events"]}
    actual=[r for r in logs if r["event"]=="door_retreat_action" and action.get(r["step"])==r["action"]]
    trace=summarize_trace(folder,observed)
    trace.update(seeds=[r["source_action"] for r in logs if r["event"]=="door_second_view_seed"],
                 actual_retreat_actions=len(actual),tracked_forward_steps=sum(r["action"]==1 for r in actual),
                 arrival_actions=[r["step"]+1 for r in logs if r["event"]=="door_retreat_arrived"],
                 holds=dict(Counter(r["reason"] for r in logs if r["event"]=="door_retreat_held")),
                 preserved_turns=sum(r["event"]=="door_retreat_turn_preserved" for r in logs),
                 preserved_translations=sum(r["event"]=="door_retreat_translation_preserved" for r in logs),
                 archived_initial_replies=sum(r["event"]=="door_archived_initial_reply" for r in logs),
                 whole_frame_checks=[
                     dict(action_number=r["step"]+1,candidates=r["candidates"],admitted=r["admitted"])
                     for r in logs if r["event"]=="door_full_outline_gate"])
    return dict(same_restored_state=not checks,state_differences=checks,first_action=12,budget=47,
                result=results,trace=trace)


if __name__=="__main__":
    print(json.dumps({arm:summarize(arm) for arm in sys.argv[1:]},indent=2))
