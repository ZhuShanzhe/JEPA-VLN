"""Replay actual control actions and verify range, new credit, and visible target counts."""
import json
from pathlib import Path
import sys

from habitat.sims.habitat_simulator.actions import HabitatSimActions
from evaluation.main.evaluator import _near_target_ids
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / sub) for sub in ("door_jepa_closed_loop_20261202","registered_instance_audit_20261201")]
from summary_closed import run_data
from audit_score_pairs import audit as audit_identity_pairs
from sources import case, evidence, environment, _env_action, _reset_environment


def audit(first_action, budget=28):
    arm = f"report_{first_action}" if budget == 28 else f"report_{first_action}_one"
    branch, _ = run_data(HERE / "trials" / arm)
    return replay(branch, verify_scoring=True)


def interrupted_report():
    """Recover the completed report action, leaving the stalled follow-up outside the score."""
    receipt = json.loads((HERE / "stalled_report_receipt.json").read_bytes())
    logs = HERE.parent / "mapping_runtime/runs" / receipt["run_id"] / "agent"
    motion = [json.loads(line) for line in (logs / "action_trace.jsonl").read_bytes().splitlines()]
    provenance = [json.loads(line) for line in (logs / "persistent_revisit.jsonl").read_bytes().splitlines()]
    decisions = [json.loads(line) for line in (logs / "vlm_calls.jsonl").read_bytes().splitlines()]
    _, _, episode = evidence("fixed_jepa", case(32))
    cut = 72
    assert [r["actual_action"]["id"] for r in motion[:cut]] == [r["action"] for r in episode["paper"]["steps"][:cut]]
    assert motion[cut]["step"] == cut and motion[cut]["actual_action"]["id"] == 6
    assert any(row["step"] == cut and row["event"] == "door_positive_report_emitted" for row in provenance)
    assert any(row["ok"] and row.get("context", {}).get("step") == cut
               and (row.get("parsed_output") or {}).get("action") == "REPORT_FOUND" for row in decisions)
    stats = replay({"cut": cut, "events": [{"action": 6}]}, verify_scoring=False)
    return dict(stats, interrupted_after_report=True, verified_actions=1, planned_actions=28)


def replay(branch, *, verify_scoring):
    _, archive, episode = evidence("fixed_jepa", case(32))
    env, ds, item = environment(archive, episode)
    cut = branch["cut"]
    credited = {oid for row in episode["report_events"] if row["step"] < cut for oid in row["new_targets"]}
    started = len(credited)
    reports = []
    try:
        _reset_environment(env, item, ds)
        agent = env.sim.get_agent(0)
        for step, row in enumerate(episode["paper"]["steps"][:cut] + branch["events"]):
            position = agent.get_state().position
            action = row["action"]
            if step < cut:
                assert np.linalg.norm(position - row["position_before"]) <= .002
            if step >= cut and action == 6:
                near = set(_near_target_ids(position,item.target_object_ids,item.target_positions,
                                            .25,env.sim.pathfinder,item.view_points))
                new = near - credited
                if verify_scoring:
                    assert len(new) == row["new"] and bool(not near) == row["false_outside"]
                credited.update(new)
                semantic = env.sim.get_sensor_observations()["semantic"]
                pixels = [int(np.count_nonzero(semantic == oid)) for oid in new]
                reports.append(dict(action_number=step+1,new=len(new),outside_range=not near,
                                    repeated=bool(near and not new),
                                    newly_credited_targets_visible=sum(x > 0 for x in pixels),
                                    target_pixel_counts=sorted(pixels)))
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
            else:
                assert action in (0,6)
    finally:
        env.close()
    return dict(targets_credited_before=started, targets_credited_after=len(credited),
                all_reports=reports, independently_counted_new=len(credited)-started,
                independently_counted_false=sum(row["outside_range"] for row in reports),
                independently_counted_repeats=sum(row["repeated"] for row in reports))


if __name__ == "__main__":
    if sys.argv[1] == "interrupted":
        result = interrupted_report()
    elif sys.argv[1] == "identity":
        result = audit_identity_pairs(HERE / "trials" / f"report_{int(sys.argv[2])}",
                                      include_credit_history=True)
    else:
        result = audit(*map(int, sys.argv[1:]))
    print(json.dumps(result,indent=2))
