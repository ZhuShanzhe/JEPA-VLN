"""Find archived views of a not-yet-credited white door for a held-out closed loop."""
import json
from pathlib import Path
import sys

import numpy as np
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from evaluation.main.evaluator import _near_target_ids

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "registered_instance_audit_20261201"))
from sources import case, evidence, environment, _env_action, _reset_environment


def find():
    receipt, result, episode = evidence("fixed_jepa", case(32))
    env, ds, item = environment(result, episode)
    archive = ROOT / "mapping_runtime/runs" / receipt["evidence"]["server_run"] / "mapping/diagnostics" / (
        episode["episode_id"] + "_frames")
    motion = [json.loads(line) for line in (result.parent / "agent/action_trace.jsonl").read_bytes().splitlines()]
    milestones = {row["step"]: row["new_targets"] for row in episode["report_events"]}
    credited = set()
    rows = []
    try:
        _reset_environment(env, item, ds)
        agent = env.sim.get_agent(0)
        for step, row in enumerate(episode["paper"]["steps"]):
            position = agent.get_state().position
            assert np.linalg.norm(position - row["position_before"]) <= .002
            action = row["action"]
            near = set(_near_target_ids(position, item.target_object_ids, item.target_positions,
                                        .25, env.sim.pathfinder, item.view_points))
            uncredited = near - credited
            if uncredited:
                semantic = env.sim.get_sensor_observations()["semantic"]
                biggest = max(np.count_nonzero(semantic == oid) for oid in uncredited) * 320**2 // semantic.size
                fid = motion[step].get("mapping_frame_id")
                mapped = fid is not None and (archive / f"rgb_{fid:06d}.jpg").is_file()
                rows.append(dict(first_action=step+1, visible_pixels=int(biggest), in_range=len(uncredited),
                                 archived_rgb=mapped, already_credited=len(credited)))
            credited.update(milestones.get(step, ()))
            if action in (1, 2, 3):
                agent.act(getattr(HabitatSimActions, _env_action(action)))
            elif action in (4, 5):
                env.task.actions[_env_action(action)].step(task=env.task)
            else:
                assert action in (0, 6)
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    print(json.dumps(find(), indent=2))
