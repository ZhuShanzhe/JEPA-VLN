"""Counterfactual yaw sweep at the actual start of the interrupted mirror plan."""
import json
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from omegaconf import OmegaConf
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment, _env_action, _near_target_ids

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RT = ROOT / "mapping_runtime"
sys.path.insert(0, str(RT / "analysis/visibility"))
from visibility_replay import digest, view_signature


def read(p):
    return json.loads(p.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-geometry-inputs", action="store_true")
    save_frames = parser.parse_args().save_geometry_inputs
    frames_dir = HERE/"private_rgb"
    if save_frames:
        frames_dir.mkdir(mode=0o700,exist_ok=True)
    row, = [r for r in read(RT/"pilots/jepa_round1_five_20261120/panel.json")["rows"] if r["ordinal"] == 21]
    eid = row["episode_id"]
    rec = read(RT/"pilots/most_live_revisit_20261129/comparison/accepted/second"/(eid+".json"))
    path = Path(rec["result"])
    assert digest(path) == rec["result_sha256"]
    doc = read(path)
    ep, = doc["episodes"]
    args = doc["manifest"]["arguments"]
    group = Path(args["dataset_dir"])/row["scene"]
    data = run_eval.load_custom_dataset(*(str(group/(s+".json")) for s in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item, = [e for e in data if e.episode_id == eid]
    data.episodes = [item]
    scene_root = Path(args["scene_root"])
    cfg = run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg,scene_root)
    run_eval.attach_resolved_scene_paths(data,scene_root)
    sim = cfg.habitat.simulator
    rgb = sim.agents.main_agent.sim_sensors.rgb
    sem = OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for field in ("hfov","position","orientation"):
        sem[field] = rgb[field]
    sem.width = sem.height = 320
    with read_write(sim):
        sim.agents.main_agent.sim_sensors["semantic"] = sem
        sim.scene = item.scene_id
        sim.habitat_sim_v0.gpu_device_id = -1
    env = run_eval.Env(cfg)
    trace = [json.loads(s) for s in (path.parent/"agent/action_trace.jsonl").read_text().splitlines()]
    targets = set(map(int,item.target_object_ids))
    credited = set(map(int,ep["reached_targets"]))
    actions = ep["paper"]["steps"]
    assert [actions[i]["action"] for i in range(44,56)] == [2,3]*6
    turn_angle = float(sim.turn_angle)
    turns = round(360/turn_angle)
    assert abs(turns*turn_angle-360) < 1e-4 and turns >= 4
    rows = []
    scale_sensor = []
    try:
        obs = _reset_environment(env,item,data)
        for step in actions[:44]:
            if save_frames:
                Image.fromarray(np.asarray(obs["rgb"])[...,:3]).save(frames_dir/("past_%02d.png"%step["step"]))
                scale_sensor.append(np.asarray(env.sim.get_agent_state().position,float).ravel().tolist())
            assert np.linalg.norm(env.sim.get_agent_state().position-step["position_before"]) < .002
            if step["action_role"] == "navigate":
                obs = env.step(_env_action(step["action"]))
        start = env.sim.get_agent_state()
        assert np.linalg.norm(start.position-actions[44]["position_before"]) < .002
        frame_id = trace[44]["mapping_frame_id"]
        image = RT/"runs"/rec["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames")/("rgb_%06d.jpg"%frame_id)
        with Image.open(image) as saved:
            mae = float(abs(view_signature(np.asarray(saved))-view_signature(obs["rgb"])).mean())
        assert mae<=3
        near = set(map(int,_near_target_ids(start.position,item.target_object_ids,item.target_positions,args["threshold"],
                              pathfinder=env.sim.pathfinder,target_view_points=item.view_points)))
        max_motion = 0.
        union = set()
        for i in range(turns+1):
            if save_frames and i <= 4:
                Image.fromarray(np.asarray(obs["rgb"])[...,:3]).save(frames_dir/("current_%02d.png"%i))
                scale_sensor.append(np.asarray(env.sim.get_agent_state().position,float).ravel().tolist())
            pose = env.sim.get_agent_state()
            max_motion = max(max_motion,float(np.linalg.norm(pose.position-start.position)))
            mask = np.asarray(obs["semantic"]).squeeze()
            assert mask.shape==(320,320)
            counts = {oid:int(np.sum(mask==oid)) for oid in targets}
            seen = {oid for oid,pixels in counts.items() if pixels>0}
            union.update(seen)
            rows.append(dict(left_turns=i,actually_credited_pixels=sorted((counts[o] for o in credited),reverse=True),
                             missed_pixels=sorted((counts[o] for o in targets-credited),reverse=True)))
            if i<turns:
                obs=env.step(_env_action(2))
        assert max_motion<.002 and rows[0]["missed_pixels"]==rows[-1]["missed_pixels"]
    finally:
        env.close()
    if save_frames:
        (frames_dir/"scale_input.json").write_text(json.dumps(scale_sensor))
    summary=dict(original_step=44,turn_degrees=turn_angle,total_distinct_yaws=turns,
                 max_translation_m=max_motion,reference_rgb_mae_64=mae,targets=len(targets),
                 within_report_range=len(near),missed_within_report_range=len(near-credited),
                 distinct_visible_over_sweep=len(union),missed_visible_over_sweep=len(union-credited),
                 measured_yaws=rows)
    (HERE/"mirror_views.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k:v for k,v in summary.items() if k!="measured_yaws"},rows[0],rows[4],flush=True)


if __name__=="__main__":
    main()
