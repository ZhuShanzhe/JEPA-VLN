"""Audit physical consistency after execution; never used by the navigation policy."""
import json
from pathlib import Path
import sys

import numpy as np
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from evaluation.main.evaluator import _near_target_ids

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "door_jepa_closed_loop_20261202"))
from audit_score_pairs import audit, case, environment, evidence, _env_action, _reset_environment
from summary_color import TRIAL, ARCHIVED_TRIAL
from summary_closed import run_data


def rescore_reports(folder):
    data, _ = run_data(folder)
    _, archive, episode = evidence("fixed_jepa", case(32))
    env, dataset, item = environment(archive, episode)
    cut = data["cut"]
    credited = {instance for report in episode["report_events"] if report["step"] < cut
                for instance in report["new_targets"]}
    stats = dict(reports=0, new_instances=0, outside_reports=0, repeated_report_actions=0)
    try:
        _reset_environment(env, item, dataset)
        agent = env.sim.get_agent(0)
        history = episode["paper"]["steps"][:cut]
        for step, row in enumerate(history + data["events"]):
            action = row["action"]
            position = agent.get_state().position
            if step < cut:
                assert np.linalg.norm(position - row["position_before"]) <= .002
            if step >= cut and action == 6:
                near = set(_near_target_ids(position, item.target_object_ids, item.target_positions,
                                            .25, env.sim.pathfinder, item.view_points))
                new = near - credited
                credited.update(new)
                assert len(new) == row["new"] and bool(not near) == row["false_outside"]
                stats["reports"] += 1
                stats["new_instances"] += len(new)
                stats["outside_reports"] += not near
                stats["repeated_report_actions"] += bool(near and not new)
            if action in (1, 2, 3):
                agent.act(getattr(HabitatSimActions, _env_action(action)))
            elif action in (4, 5):
                env.task.actions[_env_action(action)].step(task=env.task)
            else:
                assert action in (0, 6)
    finally:
        env.close()
    return stats


if __name__ == "__main__":
    arms = {"color_revisit": TRIAL, "archived_conflict": ARCHIVED_TRIAL}
    print(json.dumps({arm: dict(audit(arms[arm]), independently_rescored=rescore_reports(arms[arm]))
                      for arm in (sys.argv[1:] or arms)}, indent=2))
