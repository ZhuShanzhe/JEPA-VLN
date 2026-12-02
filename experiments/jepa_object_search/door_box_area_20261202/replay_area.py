"""Score the recorded ablation actions with simulator labels used only in replay."""
import json
from pathlib import Path
import sys

import numpy as np
from habitat.sims.habitat_simulator.actions import HabitatSimActions

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_positive_report_20261202"))
from replay_positive import replay, audit_identity_pairs, case, evidence, environment, _env_action, _reset_environment
from summary_area import UNCAPPED, run_data


def verify_large_boxes(data, logs):
    boxes = {}
    for row in logs:
        if row["event"] == "door_mask_depth":
            for left, top, right, bottom in row["regions"]:
                if (right-left)*(bottom-top) > .42*518**2:
                    boxes.setdefault(row["source_step"], set()).add((left, top, right, bottom))
    if not boxes:
        return []
    _, path, episode = evidence("fixed_jepa", case(32))
    env, ds, item = environment(path, episode)
    rows = []
    try:
        _reset_environment(env, item, ds)
        agent = env.sim.get_agent(0)
        all_steps = episode["paper"]["steps"][:data["cut"]] + data["events"]
        for step, row in enumerate(all_steps[:max(boxes)+1]):
            if step in boxes:
                sem = np.squeeze(env.sim.get_sensor_observations()["semantic"])
                image_height, image_width = sem.shape
                target_ids = set(item.target_object_ids)
                for x0, y0, x1, y1 in sorted(boxes[step]):
                    region = sem[round(y0*image_height/518):round(y1*image_height/518),
                                 round(x0*image_width/518):round(x1*image_width/518)]
                    ids, counts = np.unique(region, return_counts=True)
                    pixel_share = max((n/region.size for oid, n in zip(ids, counts) if oid in target_ids), default=0.)
                    rows.append(dict(action_number=step+1, box_fraction=round((x1-x0)*(y1-y0)/518**2, 4),
                                     top_target_pixel_share=round(float(pixel_share), 4)))
            action = row["action"]
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions, _env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    data, logs = run_data(UNCAPPED)
    result = replay(data, verify_scoring=True)
    result["identity_audit"] = audit_identity_pairs(UNCAPPED, include_credit_history=True)["pairs"]
    result["large_box_audit"] = verify_large_boxes(data, logs)
    print(json.dumps(result, indent=2))
