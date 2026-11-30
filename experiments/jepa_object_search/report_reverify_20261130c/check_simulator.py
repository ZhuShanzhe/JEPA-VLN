"""Replay archived prefixes, then apply the live pre-report handler's own actions in Habitat."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from evaluation.main import run_eval
from evaluation.main.evaluator import _env_action, _reset_environment
from habitat.config import read_write

from check_native import ADAPTED, HERE, NATIVE, PANEL, LocalizedVisualVerifier, host, read, restore


def run(receipt, claim_step, output, visual):
    agent, path, ep = host(receipt, output, visual)
    document = read(path)
    args = document["manifest"]["arguments"]
    scene_dir = Path(args["dataset_dir"]) / ep["episode_id"].split("_ep")[0]
    dataset = run_eval.load_custom_dataset(*(str(scene_dir/(k+".json")) for k in ("episodes","queries","goals")),
                                          goal_type=args["goal_type"])
    item, = [episode for episode in dataset if episode.episode_id == ep["episode_id"]]
    dataset.episodes = [item]
    config = run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(config, Path(args["scene_root"]))
    run_eval.attach_resolved_scene_paths(dataset, Path(args["scene_root"]))
    with read_write(config.habitat.simulator):
        config.habitat.simulator.scene = item.scene_id
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = -1
    env = run_eval.Env(config)
    try:
        sensors = _reset_environment(env, item, dataset)
        rows = ep["paper"]["steps"]
        claims = ep["paper"]["agent_trace"]["final_memory"]["report_claims"]
        claims_by_step = {c["step"]:c for c in claims}
        prior_reports = []
        previous = None
        for row in rows[:claim_step]:
            t = row["step"]
            if t in claims_by_step:
                c = claims_by_step[t]
                old_obs = restore(agent,path,ep,c,previous)
                decision = SimpleNamespace(action="REPORT_FOUND",target_id=c["instance_id"])
                act = agent._execute_decider_result(old_obs,decision,"arrival")
                prior_reports.append(dict(step=t,action=act))
                assert act == row["action"] == 6
            else:
                agent._review_feedback(SimpleNamespace(step_count=t,previous_action=previous))
            if 1 <= row["action"] <= 5:
                sensors = env.step(_env_action(row["action"]))
            previous = row["action"]
        start = np.asarray(env.sim.get_agent_state().position).copy()
        start_error = np.linalg.norm(start-rows[claim_step]["position_before"])
        assert start_error < .002
        claim, = [c for c in claims if c["step"] == claim_step]
        previous = rows[claim_step-1]["action"]
        obs = restore(agent, path, ep, claim, previous)
        actions = []
        camera_shape = None
        for index in range(7):
            obs.step_count = claim_step + index
            obs.previous_action = previous
            obs.rgb = np.ascontiguousarray(sensors["rgb"][..., :3])
            camera_shape = list(obs.rgb.shape)
            agent._last_observation = obs
            agent._last_frontier_step = obs.step_count
            agent._review_feedback(obs)
            if index:
                action = agent._handle_scan(obs)
            else:
                decision = SimpleNamespace(action="REPORT_FOUND", target_id=claim["instance_id"])
                action = agent._execute_decider_result(obs, decision, "arrival")
            actions.append(int(action))
            if action == 6 or agent._rr_active is None:
                break
            assert action in (1,2,3)
            sensors = env.step(_env_action(action))
            previous = action
        end = np.asarray(env.sim.get_agent_state().position)
        return dict(actions=actions, physical_actions=actions[:-1], prior_reports=prior_reports,
                    report_count=agent._reported_count,
                    pending=claim["instance_id"] in agent._rr_pending,
                    initial_position_error_m=float(start_error),
                    displacement_during_review_m=float(np.linalg.norm(end-start)), rgb_shape=camera_shape)
    finally:
        env.close()


def main():
    clock_id, = [r["episode_id"] for r in read(PANEL)["rows"] if r["ordinal"] == 1]
    mirror_id, = [r["episode_id"] for r in read(PANEL)["rows"] if r["ordinal"] == 21]
    visual = LocalizedVisualVerifier()
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            baseline = run(NATIVE/(clock_id+".json"), 65, temp, visual)
            disputed = run(ADAPTED/(clock_id+".json"), 70, temp, visual)
            mirror = run(ADAPTED/(mirror_id+".json"), 261, temp, visual)
    finally:
        visual.close()
    assert baseline["actions"] == [6] and baseline["report_count"] == 1
    assert disputed["physical_actions"] == [2]*6 and not disputed["report_count"] and disputed["pending"]
    assert disputed["displacement_during_review_m"] < 1e-4
    assert mirror["prior_reports"] == [{"step":70,"action":6},{"step":237,"action":6}]
    assert mirror["physical_actions"] == [2]*6 and mirror["pending"] and mirror["report_count"]==2
    assert mirror["displacement_during_review_m"] < 1e-4
    result = {"native_clock_65":baseline,"adapted_clock_70":disputed,"adapted_mirror_261":mirror,"paid_calls":0,
              "scope":"Live simulator RGB/physical actions after replaying archived prefix. Native report-site memories and upper decisions restored."}
    (HERE/"sim_contract.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
