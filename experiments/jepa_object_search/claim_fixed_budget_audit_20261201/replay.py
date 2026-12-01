"""Offline only. Recover exact official distance options, per-instance visibility and report-frame identity."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from omegaconf import OmegaConf
from PIL import Image
from evaluation.main import run_eval
from evaluation.main.evaluator import _env_action,_reset_environment
from common import CASES,HERE,PROFILES,ROOT,RT,case,digest,evidence,lines,put,read,receipt_for


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def both(profile,c,r,ep):
    cache=ROOT/"most_live_comparison/private"
    if profile=="native":
        directory=cache/"native"
        vis_path=RT/"analysis/visibility/native_20261115/verified"/(c["episode_id"]+".json")
    elif profile.startswith("old_"):
        directory=cache/("shared_claim_"+profile.split("_")[1])
        vis_path=directory/(c["episode_id"]+"_visibility.json")
    else:
        directory=HERE/"private"/profile
        vis_path=directory/(c["episode_id"]+"_visibility.json")
        if not (directory/(c["episode_id"]+"_audit.json")).is_file():
            verifier=load("frozen_replay",ROOT/"most_live_comparison/audit.py")
            verifier.HERE=HERE
            verifier.replay_one(c,profile,receipt_for(profile,c).parent)
    dist=read(directory/(c["episode_id"]+"_audit.json"));v=read(vis_path)
    assert r["result_sha256"]==dist["result_sha256"]==v["source_result_sha256"]
    assert v["thresholds"]["moderate"]==[103,2] and v["semantic_resolution"]==[320,320]
    assert v["steps_replayed"]==ep["steps_taken"] and v["max_position_error_m"]<.002 and v["reference_rgb_frames"]>=4 and v["max_reference_rgb_mae_at_64"]<=3
    return dist,v


def report_frames(r,path,ep):
    rr=load("archived_camera",ROOT/"shared_report_visibility_20261201/render_reports.py")
    args=read(path)["manifest"]["arguments"];ids=set(ep["paper"]["episode_definition"]["target_object_ids"])
    by={e["step"]:e for e in ep["report_events"]}
    if not by:return {}
    group=Path(args["dataset_dir"])/ep["episode_id"].split("_ep")[0]
    ds=run_eval.load_custom_dataset(*(str(group/(k+".json")) for k in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item,=[e for e in ds if e.episode_id==ep["episode_id"]];ds.episodes=[item]
    assert ids==set(map(int,item.target_object_ids))
    cfg=run_eval.load_habitat_config(args["config"]);sr=Path(args["scene_root"])
    run_eval.configure_hm3d_scene_root(cfg,sr);run_eval.attach_resolved_scene_paths(ds,sr)
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for f in ("hfov","position","orientation","width","height"):sem[f]=rgb[f]
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
        cfg.habitat.simulator.agents.main_agent.sim_sensors["semantic"]=sem
    trace=lines(path.parent/"agent/action_trace.jsonl");steps=ep["paper"]["steps"]
    assert [t["actual_action"]["id"] for t in trace]==[s["action"] for s in steps]
    out={}
    env=run_eval.Env(cfg)
    try:
        _reset_environment(env,item,ds);ag=env.sim.get_agent(0)
        for t,s in enumerate(steps[:max(by)+1]):
            assert s["step"]==trace[t]["step"]==t
            st=ag.get_state();assert np.linalg.norm(st.position-s["position_before"])<.002
            if t in by:
                frame=env.sim.get_sensor_observations();a=st.sensor_states["rgb"];b=st.sensor_states["semantic"]
                assert np.allclose(a.position,b.position,atol=1e-6) and abs(abs(np.dot(a.rotation.components,b.rotation.components))-1)<1e-5
                sem_image=np.squeeze(frame["semantic"]);assert sem_image.shape==(1280,1280)==frame["rgb"].shape[:2]
                s0=rr.view_signature(frame["rgb"]);errs={"current":[],"mapping":[]}
                for kind,f in rr.reference_images(path,r,ep,t,trace[t]):
                    with Image.open(f) as img:
                        errs[kind].append(float(np.abs(rr.view_signature(np.array(img.convert("RGB")))-s0).mean()))
                valid=errs["current"] or errs["mapping"]
                out[t]=dict(aligned=bool(valid) and max(valid)<=3,archive_mae=max(valid) if valid else None,
                            pixels={oid:int(np.count_nonzero(sem_image==oid)) for oid in ids})
            act=s["action"]
            if act in (1,2,3):ag.act(getattr(HabitatSimActions,_env_action(act)))
            elif act in (4,5):env.task.actions[_env_action(act)].step(task=env.task)
            else:assert act in (0,6)
    finally:env.close()
    return out


def process(profile,n):
    assert os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1" and os.environ["CUDA_VISIBLE_DEVICES"]==""
    c=case(n);r,path,ep=evidence(profile,c);target=HERE/f"private/{profile}/case_{n}.json"
    if target.is_file():
        assert read(target)["result_sha256"]==r["result_sha256"] and read(target)["audit_source"]==digest(Path(__file__))
        return
    d,v=both(profile,c,r,ep)
    frames=report_frames(r,path,ep)
    if not profile.startswith("fixed"):
        name=profile.split("_")[-1]
        old=read(ROOT/"shared_report_visibility_20261201"/f"private_{name}_{n}.json")
        for old_event in old["reports"]:
            t=old_event["step"];f=frames[t]
            assert f["aligned"]==old_event["aligned"] and max(f["pixels"].values())==old_event["max_any"]
            e,=[e for e in ep["report_events"] if e["step"]==t]
            assert sum(f["pixels"][i]>0 for i in e["new_targets"])==old_event["any_visible_new"]
    private=dict(result_sha256=r["result_sha256"],receipt_sha256=digest(receipt_for(profile,c)),audit_source=digest(Path(__file__)),
        distance_source_sha256=digest(ROOT/"most_live_comparison/audit.py"),semantic_replay_sha256=v["source_script_sha256"],
        first_near=d["first_near"],terminal_only=d["final_position_only"],
        target_vis={str(t["id"]):{k:t["exposure"][k]["first_qualifying_step"] for k in ("any","moderate")} for t in v["targets"]},
        frames=frames,replay_steps=v["steps_replayed"],sampled_rgb_frames=v["reference_rgb_frames"],max_sample_rgb_mae=v["max_reference_rgb_mae_at_64"],
        max_position_error=v["max_position_error_m"])
    put(target,private)
    print("replay verified",profile,n,ep["steps_taken"],len(frames),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("profile",choices=PROFILES);p.add_argument("ordinal",type=int,choices=tuple(CASES));a=p.parse_args()
    process(a.profile,a.ordinal)
