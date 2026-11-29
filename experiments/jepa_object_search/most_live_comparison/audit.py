"""Audit accepted native HM3D trajectories and compare new arms against the frozen five."""
import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from habitat.config import read_write
from evaluation.main import run_eval
from evaluation.main.evaluator import _env_action, _near_target_ids, _reset_environment


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RT = ROOT / "mapping_runtime"
PANEL = RT / "pilots/jepa_round1_five_20261120/panel.json"
LIVE_ACCEPTED = RT / "pilots/most_live_revisit_20261129/comparison/accepted/second"
VIS = RT / "analysis/visibility"
PANEL_HASH = "ae7f55150231e0a7f8aed2a715970e78034215813e4844ce74df0e57c67a92d2"
LABEL = {1:"时钟", 14:"彩色风景画", 21:"镜子", 32:"白门", 39:"灯"}
sys.path.insert(0, str(VIS))
from visibility_replay import replay as visibility_replay


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == value, path
        return
    temp = path.with_suffix(".partial." + str(os.getpid()))
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def replay_one(case, label, accepted):
    eid = case["episode_id"]
    baseline_ref = read(Path(case["ref"]))
    reference = read(accepted / (eid + ".json")) if accepted else baseline_ref
    path = Path(reference["result"])
    assert reference["episode_id"] == eid and digest(path) == reference["result_sha256"]
    assert digest(Path(baseline_ref["result"])) == case["result_sha256"] == baseline_ref["result_sha256"]
    doc = read(path)
    ep, = doc["episodes"]
    paper = ep["paper"]
    base_doc = read(Path(baseline_ref["result"]))
    base, = base_doc["episodes"]
    args = doc["manifest"]["arguments"]
    assert ep["episode_id"] == eid and paper["status"] == "ok" and not ep["timed_out"]
    assert ep["required_target_count"] == case["quota"] and ep["max_steps_budget"] == 300
    for key in ("goal_text", "goal_type", "sensor_hfov", "sensor_width", "sensor_height", "action_protocol"):
        assert ep[key] == base[key], key
    for key in ("start_position","start_rotation","target_object_ids","target_positions","view_points"):
        assert paper["episode_definition"][key] == base["paper"]["episode_definition"][key], key
    for key in ("config","scene_root","goal_type","action_protocol","threshold","seed","max_steps","max_steps_per_target"):
        assert args[key] == base_doc["manifest"]["arguments"][key], key
    assert args["threshold"] == .25 and args["action_protocol"] == "goat"
    assert paper["agent_trace_status"] == "available" and not paper["agent_trace"]["capture_errors"]
    assert paper["agent_trace"]["decision_model"] == base["paper"]["agent_trace"]["decision_model"] == "gpt-4o-2024-11-20"
    service = RT / "runs" / reference["evidence"]["server_run"]
    private = HERE / "private" / label
    private.mkdir(parents=True, exist_ok=True)
    vis_path = (private / (eid + "_visibility.json") if accepted else VIS / "native_20261115/verified" / (eid + ".json"))
    if not vis_path.exists():
        visibility_replay(path, service, vis_path)
    vis = read(vis_path)
    assert vis["source_result_sha256"] == digest(path) and vis["max_position_error_m"] < .002
    assert vis["reference_rgb_frames"] >= 4 and vis["max_reference_rgb_mae_at_64"] <= 3
    assert vis["reported_distinct"] == ep["found_count"] and vis["steps_replayed"] == ep["steps_taken"]
    assert all((path.parent / "agent" / n).is_file() for n in ("action_trace.jsonl","decision_trace.jsonl","vlm_calls.jsonl"))
    group = Path(args["dataset_dir"]) / case["scene"]
    data = run_eval.load_custom_dataset(*(str(group / (n + ".json")) for n in ("episodes","queries","goals")), goal_type=args["goal_type"])
    item, = [r for r in data if r.episode_id == eid]
    data.episodes = [item]
    scene_root = Path(args["scene_root"])
    cfg = run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg, scene_root)
    run_eval.attach_resolved_scene_paths(data, scene_root)
    assert Path(item.scene_id).is_file()
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene = item.scene_id
        assert os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1"
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id = -1
    env = run_eval.Env(cfg)
    all_ids = set(map(int, item.target_object_ids))
    reached = set()
    credited = set()
    first_near = {}
    nsteps = ep["steps_taken"]
    reports = {r["step"]: r for r in ep["report_events"]}
    assert nsteps == len(paper["steps"]) and len(reports) == ep["stop_count"] == len(ep["report_events"])
    max_err = 0
    try:
        _reset_environment(env, item, data)
        @lru_cache(maxsize=None)
        def near(p):
            return set(map(int,_near_target_ids(p, item.target_object_ids, item.target_positions, args["threshold"],
                           pathfinder=env.sim.pathfinder, target_view_points=item.view_points)))

        for i, step in enumerate(paper["steps"]):
            assert step["step"] == i
            p = np.asarray(env.sim.get_agent_state().position)
            diff = float(np.linalg.norm(p-step["position_before"]))
            assert diff < .002
            max_err = max(diff, max_err)
            can = near(tuple(map(float,p)))
            reached.update(can)
            for oid in can:
                first_near.setdefault(oid,i)
            if step["action_role"] == "target_found":
                event = reports[i]
                assert can == set(event["near_targets"]) and can - credited == set(event["new_targets"])
                credited.update(can)
            else:
                assert i not in reports
            if step["action_role"] == "navigate":
                env.step(_env_action(step["action"]))
        end = env.sim.get_agent_state().position
        assert np.linalg.norm(end-ep["trajectory_positions"][-1]["position"]) < .002
        last_only = near(tuple(map(float,end))) - reached
    finally:
        env.close()
    assert credited == set(ep["reached_targets"]) and len(credited) == ep["found_count"]
    quota = case["quota"]
    assert bool(ep["success"]) == (len(credited) >= quota)
    moderate = {t["id"] for t in vis["targets"] if t["exposure"]["moderate"]["first_qualifying_step"] is not None}
    k_reached = min(quota, len(reached))
    k_credited = min(quota, len(credited))
    gaps = {"never_reached_reportable": quota-k_reached, "reached_but_not_credited": k_reached-k_credited}
    row = dict(ordinal=case["ordinal"], target=LABEL[case["ordinal"]], quota=quota, found=len(credited),
               capped_found=k_credited, success=bool(ep["success"]), steps=nsteps,
               end_reason=paper["completion"]["termination_reason"], reports=len(reports),
               repeated_reports=sum(bool(r["near_targets"]) and not r["new_targets"] for r in reports.values()),
               reports_outside_all_targets=sum(not r["near_targets"] for r in reports.values()),
               counts_reported_new=sum(bool(r["new_targets"]) for r in reports.values()),
               eligible_in_world=len(all_ids), reached_during_actionable_states=len(reached),
               last_position_only=len(last_only), moderate_visual_exposure=len(moderate),
               moderate_but_never_reached=len(moderate-reached), reached_without_moderate_exposure=len(reached-moderate),
               reached_but_uncredited_instances=len(reached-credited), quota_gaps=gaps,
               max_replay_pose_error_m=max_err, rgb_positions_checked=vis["reference_rgb_frames"],
               max_rgb_reference_mae=vis["max_reference_rgb_mae_at_64"],
               mapping_caption_calls=reference["evidence"]["caption_calls"], upper_decisions=reference["evidence"]["decision_trace_calls"])
    save(private / (eid + "_audit.json"), dict(result_sha256=digest(path), evidence_dir=str(path.parent),
         scene=str(item.scene_id),config=args["config"],model=paper["agent_trace"]["decision_model"],
         result_receipt=str(accepted / (eid + ".json") if accepted else case["ref"]),
         first_near=first_near if not first_near else {str(k):v for k,v in first_near.items()},
         credited=sorted(credited),moderate=sorted(moderate), final_position_only=sorted(last_only), row=row))
    return row


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true", help="Check the current five-case HM3D integration")
    cli.add_argument("--label")
    cli.add_argument("--accepted-dir",type=Path)
    cli.add_argument("--case",type=int,choices=tuple(LABEL))
    a=cli.parse_args()
    os.umask(0o077)
    if a.live:
        if a.label or a.accepted_dir:
            cli.error("--live fixes both the run label and its accepted receipt directory")
        a.label="live_revisit"
        a.accepted_dir=LIVE_ACCEPTED
    if a.label is None:
        a.label="native"
    if not a.label.isidentifier() or (a.label=="native") != (a.accepted_dir is None):
        raise ValueError("Use native for the original arm and a unique label for a separate accepted directory")
    assert digest(PANEL)==PANEL_HASH
    cases=read(PANEL)["rows"]
    assert [r["ordinal"] for r in cases]==list(LABEL)
    if a.case is not None: cases=[r for r in cases if r["ordinal"]==a.case]
    if a.accepted_dir:
        missing=[r["ordinal"] for r in cases if not (a.accepted_dir / (r["episode_id"]+".json")).is_file()]
        if missing:
            print("Pending native acceptance for frozen cases: "+", ".join(map(str,missing)),file=sys.stderr)
            return 2
    rows=[replay_one(c,a.label,a.accepted_dir) for c in cases]
    res=dict(cases=rows, check="Post-episode physical replay. Original official report scorer at every actual action input; no model calls.")
    if a.accepted_dir:
        base={r["ordinal"]:r for r in read(HERE/"native.json")["cases"]}
        res["differences"]=[{k:r[k]-base[r["ordinal"]][k] for k in
                            ("found","capped_found","success","steps","reached_during_actionable_states","moderate_visual_exposure")} for r in rows]
        for d,r in zip(res["differences"],rows):d["ordinal"]=r["ordinal"]
    suffix="" if a.case is None else "_"+str(a.case)
    save(HERE/(a.label+suffix+".json"),res)
    print([(r["ordinal"],r["found"],r["reached_during_actionable_states"],r["quota_gaps"]) for r in rows])


if __name__=="__main__":sys.exit(main())
