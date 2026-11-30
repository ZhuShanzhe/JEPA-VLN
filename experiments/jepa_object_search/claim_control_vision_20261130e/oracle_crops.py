"""Offline audit only. Join the actual source boxes to annotated pixels after policy inference."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_env_action

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
sys.path.insert(0,str(RT/"analysis/visibility"))
from visibility_replay import view_signature


def read(p):return json.loads(Path(p).read_bytes())


def one(c,group,receipt):
    loc=Path(receipt["result"])
    ep,=(doc:=read(loc))["episodes"]
    assert c["eid"]==ep["episode_id"]
    opts=doc["manifest"]["arguments"];eid=ep["episode_id"]
    out=HERE/"private_oracle"/group/(c["run"]+".json");out.parent.mkdir(parents=True,exist_ok=True)
    if out.is_file():return
    events={r["step"]:r for r in ep["report_events"]}
    selected={r["step"] for r in c["rows"] if r["decision"]=="reobserve" or group=="dev"}
    if not selected:out.write_text("[]");return
    tr=ep["paper"]["agent_trace"]
    obs={o["observation_id"]:o for o in tr["observations"]}
    acts=[json.loads(l) for l in (loc.parent/"agent/action_trace.jsonl").read_text().splitlines()]
    diag=RT/"runs"/receipt["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames")
    crop_jobs=defaultdict(list)
    checked={}
    for claim in tr["final_memory"]["report_claims"]:
        st=claim["step"]
        if st not in selected:continue
        seen=set()
        for oi in reversed(claim["observation_ids"]):
            o=obs[oi];fid=o["frame_id"];box=o["bbox"]
            if fid is None or not box:continue
            k=(int(fid),tuple(box))
            if k in seen:continue
            seen.add(k)
            img=diag/f"rgb_{fid:06d}.jpg"
            if img.is_file():
                with Image.open(img) as im:sig=view_signature(np.asarray(im.convert("RGB")))
                for at in acts:
                    if at["step"]<=st and at.get("mapping_frame_id")==fid:
                        crop_jobs[at["step"]].append((st,k,box,sig))
            if len(seen)>=3:break
        checked[st]=dict(total_sources=len(seen),verified={},current=None)
    scene=eid.split("_ep")[0];base=Path(opts["dataset_dir"])/scene
    data=run_eval.load_custom_dataset(*(str(base/(k+".json")) for k in ("episodes","queries","goals")),goal_type=opts["goal_type"])
    item,=[e for e in data if e.episode_id==eid];data.episodes=[item]
    cfg=run_eval.load_habitat_config(opts["config"]);run_eval.configure_hm3d_scene_root(cfg,Path(opts["scene_root"]))
    run_eval.attach_resolved_scene_paths(data,Path(opts["scene_root"]))
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for fld in ("hfov","position","orientation"):sem[fld]=rgb[fld]
    sem.width=sem.height=320
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.agents.main_agent.sim_sensors["semantic"]=sem
        cfg.habitat.simulator.scene=item.scene_id;cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg);ids=list(map(int,item.target_object_ids))
    try:
        frame=_reset_environment(env,item,data)
        for st,row in enumerate(ep["paper"]["steps"]):
            if st>max(selected):break
            for report,key,box,sig in crop_jobs[st]:
                err=float(np.abs(view_signature(frame["rgb"])-sig).mean())
                if err>3.:continue
                x,y,u,v=np.array(box,float)*320/518
                patch=np.asarray(frame["semantic"])[max(0,int(y)):min(320,int(np.ceil(v))),max(0,int(x)):min(320,int(np.ceil(u)))]
                count=int(np.isin(patch,ids).sum())
                same=int(np.isin(patch,list(map(int,events[report]["new_targets"]))).sum())
                checked[report]["verified"][str(key)]=dict(all_task_pixels=count,official_new_pixels=same,rgb_error=round(err,3))
            if st in selected:
                assert np.linalg.norm(np.array(env.sim.get_agent_state().position)-row["position_before"])<.002
                checked[st]["current"]=int(np.isin(frame["semantic"],ids).sum())
            if 1<=row["action"]<=5:frame=env.step(_env_action(row["action"]))
    finally:env.close()
    ans=[]
    for st,d in checked.items():
        a=list(d["verified"].values())
        status=("annotated_target_in_source" if any(r["all_task_pixels"]>0 for r in a) else
                "no_annotated_target_in_verified_boxes" if len(a)==d["total_sources"] and a else "incomplete_source_registration")
        ans.append(dict(step=st,official_new=bool(events[st]["new_targets"]),status=status,
            max_task_px=max([r["all_task_pixels"] for r in a],default=None),
            max_credited_px=max([r["official_new_pixels"] for r in a],default=None),
            source_counts=[len(a),d["total_sources"]],max_rgb_error=max([r["rgb_error"] for r in a],default=None),
            current_px=d["current"]))
    out.write_text(json.dumps(ans))


if __name__=="__main__":
    os.umask(0o077)
    native=RT/"batch/campaigns/native_20261115/accepted/native"
    sources={r["run_id"]:r for d in [native,RT/"pilots/opening_verify_first2_20261130c/comparison/accepted/second",RT/"pilots/most_live_revisit_20261129/comparison/accepted/second"] for f in d.glob("*.json") for r in [read(f)]}
    jobs=[(c,g,sources[c["run"]]) for g in ("heldout","dev","controls") for c in read(HERE/("private_"+g+".json"))]
    for c,g,r in jobs[int(sys.argv[1])::int(sys.argv[2])]:one(c,g,r)
