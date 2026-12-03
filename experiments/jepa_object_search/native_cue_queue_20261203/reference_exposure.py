"""Measure how much of the outstanding instance was visible before the old selection calls."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "door_cue_schedule_20261202"))
import live_audit as audit


def main():
    previous = ROOT / "native_selection_route_20261203"
    accepted, = (previous / "trials" / "native_route").glob("*/accepted.json")
    read = audit.read
    assert hashlib.sha256(accepted.with_name("branch.json").read_bytes()).hexdigest() == read(accepted)["result_sha"]
    actions = read(accepted.with_name("executed_actions_private.json"))
    reference = read(previous / "summary.json")
    assert reference["cut"] == 228 and len(actions) == 256
    _, path, episode = audit.evidence("fixed_jepa", audit.case(32))
    env, dataset, item = audit.environment(path, episode)
    fractions = {}
    visible = set()
    third = int(item.target_object_ids[4])

    class Replay(audit.RecordedActions):
        def act(self, obs):
            step = int(obs.step_count)
            if reference["cut"] <= step < len(actions):
                masked = np.squeeze(env.sim.get_sensor_observations()["semantic"]) == third
                fractions[step + 1] = float(masked.mean())
                if np.count_nonzero(masked) >= 103:
                    visible.add(step + 1)
            return super().act(obs)

    try:
        score, = audit.evaluate(env, dataset, Replay(actions + [9]), max_steps=300,
                                threshold=.25, action_protocol="goat", instruction_policy="first",
                                seed=0)["episodes"]
    finally:
        env.close()
    assert [r["action"] for r in score["paper"]["steps"][:len(actions)]] == actions
    row = reference["native_selection"]
    assert len(visible) == row["visible_actions"] and len(fractions) == reference["budget"]
    result = {
        "window_actions": len(fractions),
        "visible_actions_previous_definition": len(visible),
        "max_target_fraction": max(fractions.values()),
        "views_at_least_one_percent": sum(v >= .01 for v in fractions.values()),
        "views_at_least_five_percent": sum(v >= .05 for v in fractions.values()),
        "fractions_at_old_selection": [fractions[i] for i in row["selection_request_actions"]],
    }
    (HERE / "reference_exposure.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
