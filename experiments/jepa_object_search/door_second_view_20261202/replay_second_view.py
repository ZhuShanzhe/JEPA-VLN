"""Independently score reports and audit identity pairs from the run."""
import json
from pathlib import Path
import sys

import numpy as np
from habitat.sims.habitat_simulator.actions import HabitatSimActions

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_box_area_20261202"))
from replay_area import replay, audit_identity_pairs, verify_large_boxes, case, evidence, environment, _env_action, _reset_environment
from summary_second_view import TRIAL, run_data


def review_visibility(data, logs):
    seeds = [row for row in logs if row["event"] == "door_second_view_seed"]
    if not seeds:
        return []
    seed = seeds[0]
    start = seed["step"]
    by_step = {}
    for row in logs:
        if row["event"] == "door_mask_depth" and row["source_step"] >= seed["source_action"]-1:
            by_step[row["source_step"]] = row["regions"]
    _, path, episode = evidence("fixed_jepa", case(32))
    env, ds, item = environment(path, episode)
    rows = []
    try:
        _reset_environment(env, item, ds)
        agent = env.sim.get_agent(0)
        target = None
        allowed = set(item.target_object_ids)
        for step, row in enumerate(episode["paper"]["steps"][:data["cut"]] + data["events"]):
            if step >= seed["source_action"]-1:
                sem = np.squeeze(env.sim.get_sensor_observations()["semantic"])
                h, w = sem.shape
                def crop(box):
                    l, t, r, b = box
                    return sem[round(t*h/518):round(b*h/518), round(l*w/518):round(r*w/518)]
                if target is None and step == seed["source_action"]-1:
                    boxes = by_step[step]
                    def area(box):
                        return (box[2]-box[0])*(box[3]-box[1])
                    initial = crop(max(boxes, key=area))
                    ids, counts = np.unique(initial, return_counts=True)
                    target = max(((int(n), oid) for oid,n in zip(ids,counts) if oid in allowed), default=(0,None))[1]
                if target is not None and step >= start:
                    shares = [float(np.mean(crop(box)==target)) for box in by_step.get(step, [])]
                    rows.append(dict(action_number=step+1, target_screen_fraction=round(float(np.mean(sem==target)),4),
                                     candidate_target_fractions=[round(f,4) for f in shares]))
            action = row["action"]
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    data, logs = run_data(TRIAL)
    result = replay(data, verify_scoring=True)
    result["identity_audit"] = audit_identity_pairs(TRIAL, include_credit_history=True)["pairs"]
    result["large_box_audit"] = verify_large_boxes(data, logs)
    result["target_visibility_by_step"] = review_visibility(data, logs)
    print(json.dumps(result, indent=2))
