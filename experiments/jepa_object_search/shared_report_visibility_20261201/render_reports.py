"""Offline RGB-aligned task-instance labels at actual report sites. No policy or provider is loaded."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from omegaconf import OmegaConf

from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_env_action

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
sys.path.insert(0,str(RT/"analysis/visibility"))
from visibility_replay import view_signature


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dest(arm,ordinal):
    return HERE/f"private_{arm}_{ordinal}.json"


def paths(arm,n):
    cases=read(RT/"pilots/jepa_round1_five_20261120/panel.json")["rows"]
    row,=[r for r in cases if r["ordinal"]==n]
    if arm=="calibration":
        folder=RT/"pilots/opening_verify_first2_20261130c/comparison/accepted/second"
    elif arm=="native":
        folder=RT/"batch/campaigns/native_20261115/accepted/native"
    else:folder=RT/"pilots/shared_claim_five_20261201"/arm/"accepted/second"
    return folder/(row["episode_id"]+".json")


def reference_images(result,ref,ep,t,agent_trace):
    pic=RT/"runs"/ref["evidence"]["server_run"]/"mapping/diagnostics"/(ep["episode_id"]+"_frames")
    paths=[]
    fid=agent_trace["mapping_frame_id"]
    if fid is not None and (pic/f"rgb_{fid:06d}.jpg").is_file():
        paths.append(("mapping",pic/f"rgb_{fid:06d}.jpg"))
    for f in sorted((result.parent/"agent/vlm_inputs").glob(f"*_step-{t}_*current_observation.jpg")):
        paths.append(("current",f))
    return paths


def check(arm,n):
    ref_path=paths(arm,n);ref=read(ref_path);file=Path(ref["result"])
    if dest(arm,n).exists():
        assert read(dest(arm,n))["receipt"]==digest(ref_path)
        return
    assert digest(file)==ref["result_sha256"]
    data=read(file);ep,=data["episodes"];args=data["manifest"]["arguments"]
    steps=ep["paper"]["steps"];events=ep["report_events"]
    motion=[json.loads(l) for l in (file.parent/"agent/action_trace.jsonl").read_bytes().splitlines()]
    assert [m["actual_action"]["id"] for m in motion]==[x["action"] for x in steps]
    assert [e["step"] for e in events]==[i for i,v in enumerate(steps) if v["action"]==6]
    result=dict(arm=arm,ordinal=n,receipt=digest(ref_path),reports=[],reported_steps=len(events))
    if not events:
        dest(arm,n).write_text(json.dumps(result));return
    scene=ep["episode_id"].split("_ep")[0];d=Path(args["dataset_dir"])/scene
    ds=run_eval.load_custom_dataset(*(str(d/(k+".json")) for k in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item,=[x for x in ds if x.episode_id==ep["episode_id"]];ds.episodes=[item]
    ids={int(x) for x in item.target_object_ids}
    assert ids==set(ep["paper"]["episode_definition"]["target_object_ids"])
    cfg=run_eval.load_habitat_config(args["config"]);sr=Path(args["scene_root"])
    run_eval.configure_hm3d_scene_root(cfg,sr);run_eval.attach_resolved_scene_paths(ds,sr)
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for field in ("hfov","position","orientation","width","height"):sem[field]=rgb[field]
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
        cfg.habitat.simulator.agents.main_agent.sim_sensors["semantic"]=sem
    env=run_eval.Env(cfg);by={e["step"]:e for e in events};seen=set()
    try:
        _reset_environment(env,item,ds)
        ag=env.sim.get_agent(0)
        objects=env.sim.semantic_annotations().objects
        assert all(int(objects[i].id.split("_")[-1])==i for i in ids)
        for t in range(max(by)+1):
            step=steps[t];assert step["step"]==motion[t]["step"]==t
            state=ag.get_state();dp=float(np.linalg.norm(state.position-step["position_before"]))
            assert dp<.002,(n,arm,t,"pose mismatch",dp)
            if t in by:
                event=by[t];assert step["action_role"]=="target_found"
                frame=env.sim.get_sensor_observations()
                rs=state.sensor_states["rgb"];ss=state.sensor_states["semantic"]
                assert np.allclose(rs.position,ss.position,atol=1e-6) and abs(abs(np.dot(rs.rotation.components,ss.rotation.components))-1)<1e-5
                mask=np.squeeze(frame["semantic"]);assert mask.shape==frame["rgb"].shape[:2]
                replay_sig=view_signature(frame["rgb"])
                checked=[]
                for label,path in reference_images(file,ref,ep,t,motion[t]):
                    with Image.open(path) as im:diff=float(np.abs(view_signature(np.array(im.convert("RGB")))-replay_sig).mean())
                    checked.append((label,diff))
                # An archive may repeat the latest keyframe. The same-step native current image
                # has priority; if it exists, all its instances must agree with this render.
                current=[v for k,v in checked if k=="current"]
                errors=current or [v for k,v in checked if k=="mapping"]
                ok=bool(errors) and max(errors)<=3
                new=set(map(int,event["new_targets"]));near=set(map(int,event["near_targets"]))
                assert new<=ids and near<=ids and not new&seen
                pixels={oid:int(np.count_nonzero(mask==oid)) for oid in ids}
                result["reports"].append(dict(step=t,near=len(near),new=len(new),repeat=bool(near and not new),
                    official_fp=bool(event["is_false_positive"]),aligned=ok,
                    rgb_archive="current_rgb" if current else "mapper" if errors else None,
                    largest_mae=max(errors) if errors else None,pose_residual_m=dp,total_pixels=mask.size,
                    max_any=max(pixels.values()),max_new=max((pixels[k] for k in new),default=0),
                    max_near=max((pixels[k] for k in near),default=0),max_seen=max((pixels[k] for k in seen),default=0),
                    max_unseen=max((pixels[k] for k in ids-seen),default=0),
                    any_visible_new=sum(pixels[k]>0 for k in new),large_visible_new=sum(pixels[k]>=.001*mask.size for k in new)))
                seen.update(new)
            act=step["action"]
            if act in (1,2,3):
                ag.act(getattr(HabitatSimActions,_env_action(act)))
            elif act in (4,5):env.task.actions[_env_action(act)].step(task=env.task)
            else:assert act in (0,6)
    finally:env.close()
    assert len(result["reports"])==len(events)
    tmp=dest(arm,n).with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(dest(arm,n))
    print(n,arm,len(events),sum(r["aligned"] for r in result["reports"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("calibration","native","turn","jepa"))
    parser.add_argument("ordinal",type=int,choices=(1,21,14,32,39));a=parser.parse_args()
    os.umask(0o077);check(a.arm,a.ordinal)
