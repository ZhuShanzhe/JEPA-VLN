"""Separate original HM3D action playback from a bounded, post-selection control intervention."""
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"most_live_comparison"))
from audit import PANEL,PANEL_HASH,LIVE_ACCEPTED,read,digest,read_write,run_eval
from evaluation.main.evaluator import _reset_environment,_env_action,_build_agent_observation
ADAPTER=os.environ.get("RESUME_TEST_ADAPTER","most_resume_20261130")
if ADAPTER not in ("most_resume_20261130","most_resume_align_20261130"):
    raise ValueError("Select a known local candidate")
sys.path.insert(0,str(ROOT/"most_resume_20261130"))
import resume_agent
from resume_plan import RouteLease


def events(filename):
    return [json.loads(line) for line in filename.read_bytes().splitlines() if line]


def delta_yaw(value,start):
    return math.remainder(value-start,math.tau)


class Mirror:
    def __init__(self,score_view=False):
        assert digest(PANEL)==PANEL_HASH
        case,=[r for r in read(PANEL)["rows"] if r["ordinal"]==21]
        ref=read(LIVE_ACCEPTED/(case["episode_id"]+".json"))
        path=Path(ref["result"])
        assert digest(path)==ref["result_sha256"]
        doc=read(path)
        self.result_hash=ref["result_sha256"]
        ep,=doc["episodes"]
        self.credited=set(map(int,ep["reached_targets"]))
        args=doc["manifest"]["arguments"]
        assert args["action_protocol"]=="goat" and ep["max_steps_budget"]==300 and args["threshold"]==.25
        self.steps=ep["paper"]["steps"]
        self.agent_rows=events(path.parent/"agent/action_trace.jsonl")
        self.selected={}
        records=events(path.parent/"agent/revisit_decisions.jsonl")
        for row in records:
            if row["stage"]=="worker" and row.get("action")==2 and row["family"]=="pure_turn":
                i=row["step"]
                assert row["scored"] and row["remaining"]==3
                assert self.agent_rows[i]["actual_action"]["id"]==2
                if self.agent_rows[i+1]["actual_action"]["id"]!=3:continue
                assert any(r["step"]==i+1 and r["stage"]=="native_fallback" and
                           r["reason"]=="current_frame_not_mapped_or_localized" for r in records)
                self.selected[i]=row
        assert tuple(sorted(self.selected))==(44,46,48,50,52,54)
        directory=Path(args["dataset_dir"])/case["scene"]
        self.data=run_eval.load_custom_dataset(*(str(directory/(s+".json")) for s in ("episodes","queries","goals")),goal_type=args["goal_type"])
        self.item,=[i for i in self.data if i.episode_id==case["episode_id"]]
        self.data.episodes=[self.item]
        assets=Path(args["scene_root"])
        cfg=run_eval.load_habitat_config(args["config"])
        run_eval.configure_hm3d_scene_root(cfg,assets)
        run_eval.attach_resolved_scene_paths(self.data,assets)
        with read_write(cfg.habitat.simulator):
            cfg.habitat.simulator.scene=self.item.scene_id
            assert cfg.habitat.simulator.turn_angle==30 and os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1"
            cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
            if score_view:
                from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
                from omegaconf import OmegaConf
                sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors
                semantic=OmegaConf.structured(HabitatSimSemanticSensorConfig)
                for key in ("hfov","position","orientation"):semantic[key]=sensors.rgb[key]
                semantic.width=semantic.height=320
                sensors["semantic"]=semantic
        self.env=run_eval.Env(cfg)
        self.max_error=0.
        self.starts={}

    def obs(self,step,previous):
        return _build_agent_observation(self.images,self.env,self.item,"Find exactly three distinct mirror objects.",step,300,previous)

    def start(self,i):
        self.images=_reset_environment(self.env,self.item,self.data)
        previous=None
        for t in range(i+1):
            obs=self.obs(t,previous)
            err=float(np.linalg.norm(np.asarray(obs.gps)-self.steps[t]["position_before"]))
            assert err<.002
            self.max_error=max(self.max_error,err)
            if t==i:
                fingerprint=hashlib.sha256(obs.rgb.tobytes()).hexdigest()
                if i in self.starts:assert fingerprint==self.starts[i]["rgb_sha256"]
                self.starts[i]=dict(rgb_sha256=fingerprint,gps=list(obs.gps),compass=obs.compass)
                return obs
            s=self.steps[t]
            previous=s["action"]
            if s["action_role"]=="navigate":self.images=self.env.step(_env_action(previous))

    def move(self,action,step):
        assert action in (1,2,3)
        self.images=self.env.step(_env_action(action))
        return self.obs(step,action)


class SuffixServer(resume_agent.Channel):
    """Real worker, with the archived initial decision rehydrated in an arbitrary local frame."""
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(dir=HERE)
        self.path=Path(self.temp.name)/"frame.npz"
        env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
        for key in ("PYTHONPATH","LD_LIBRARY_PATH","PYTHONHOME"):env.pop(key,None)
        python=ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python"
        self.proc=subprocess.Popen([str(python),"-u",str(HERE/"worker_suffix.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        self.read("LIVE_READY",180)

    def infer(self,packet,meta):
        assert meta["resume_actions"] is not None and not meta["discard_waypoint"]
        self.calls+=1
        return super().infer(packet,dict(meta,trial=self.start,candidate_count=self.pool,
                                       rehydrated_actions=self.actions,close_goal=self.goal,rehydrated_family=self.family))


def replay(mirror,start,arm,server):
    obs=mirror.start(start)
    base=np.asarray(obs.gps)
    heading=obs.compass
    rows=[]
    origin=(0.,0.,0.)
    observed_goal=(0.,0.,math.radians(120))
    agent=object.__new__(resume_agent.ResumeRevisitAgent)
    agent._live_key=(obs.episode_id,1)
    agent._live_generation=1
    agent._live_epoch=0
    agent._live_issued_step=None
    agent._live_anchored=True
    agent._init_resume()
    node=SimpleNamespace(iid=1,reported=False)
    agent._lease=RouteLease(start,origin,1.,[2]*4,observed_goal,"pure_turn",start+22)
    agent._lease.issued(start,2)
    agent._last_motion_failed=False
    agent._instance_distance_m=lambda unused:None
    server.start=start
    server.pool=mirror.selected[start]["candidates"]
    server.actions=[2]*4
    server.goal=observed_goal
    server.family="pure_turn"
    server.calls=0
    agent._live_channel=server
    agent._note_live=lambda obs,stage,**kwargs:rows.append(dict(stage=stage,step=obs.step_count,**kwargs))
    via=[]
    headings=[]
    distances=[]

    def geometry(agent,current,node):
        if arm=="gap_persists" or current.step_count==start+1:
            return None,"current_frame_not_mapped_or_localized"
        # Positive control: evaluator GPS/heading exposed as an ideal metric map pose.
        # The native VGGT stream at this counterfactual viewpoint was never recorded.
        coord=np.asarray(current.gps)-base
        rgb=np.asarray(Image.fromarray(current.rgb[...,:3]).resize((192,192)))
        return dict(map_pose=[float(coord[0]),float(coord[2]),delta_yaw(current.compass,heading)],
                    rgb=rgb,depth=np.zeros((192,192),np.float32),scale=1.,
                    map_revision={"num_loop_closures":0},box=None),"metric_pose_control"

    def go(a):
        nonlocal obs
        obs=mirror.move(a,start+len(via)+1)
        via.append(a)
        headings.append(round(math.degrees(delta_yaw(obs.compass,heading)),4))
        distances.append(float(np.linalg.norm(np.asarray(obs.gps)-base)))

    if arm=="archive":
        for t in range(start,start+2):go(mirror.agent_rows[t]["actual_action"]["id"])
        assert via==[2,3]
    else:
        go(2)  # The frozen worker action selected in the original episode.
        cells=np.zeros((1,1),np.uint8)
        with patch.object(resume_agent.sensor_bridge,"project_native",side_effect=geometry),patch.object(
             resume_agent.sensor_bridge,"project_current_after_capture",side_effect=geometry),patch.object(
             resume_agent,"camera_patch",return_value=cells):
            for _ in range(5):
                # First missing-frame native fallback is real. On altered viewpoints the
                # fallback direction is held fixed rather than reusing an off-trajectory decision.
                result=agent._local_choice(obs,node,(3,False,False))
                last=rows[-1]
                if last["stage"]=="worker" and last.get("reason")=="completed_waypoint_return_native":
                    break
                go(result[0])
                if agent._lease is None:break
        assert agent._lease is None
    return dict(actions=via,turn_deg=headings,max_translation_m=max(distances),
                end_goal_yaw_error_deg=round(abs(120-headings[-1]),4),
                capture_attempts=sum(e["stage"]=="capture" for e in rows),
                recovery_turns=sum(e["stage"]=="recovery_scan" for e in rows),
                max_verified=max((e["confirmed"] for e in rows if e["stage"]=="waypoint_verified"),default=0),
                production_worker_calls=server.calls,
                handed_back=any(e["stage"]=="release_to_native" for e in rows))


def execute():
    os.umask(0o077)
    mirror=Mirror()
    server=SuffixServer()
    rows=[]
    try:
        for start in sorted(mirror.selected):
            arms={mode:replay(mirror,start,mode,server) for mode in ("archive","gap_persists","metric_pose_returns")}
            assert arms["archive"]["turn_deg"]==[30.,0.]
            assert arms["gap_persists"]["actions"]==[2,2,2,3] and arms["gap_persists"]["handed_back"]
            assert arms["metric_pose_returns"]["actions"]==[2]*4 and arms["metric_pose_returns"]["max_verified"]==4
            assert arms["metric_pose_returns"]["production_worker_calls"]==3
            assert max(r["max_translation_m"] for r in arms.values())<.002
            rows.append(dict(step=start,arms=arms))
    finally:
        mirror.env.close()
        server.close()
    out=dict(result_sha256=mirror.result_hash,n=len(rows),
             unique_start_images=len({r["rgb_sha256"] for r in mirror.starts.values()}),
             max_historical_prefix_error_m=mirror.max_error,
             unique_positions=len({tuple(r["gps"]) for r in mirror.starts.values()}),
             max_start_yaw_difference_deg=max(abs(math.degrees(delta_yaw(r["compass"],mirror.starts[44]["compass"]))) for r in mirror.starts.values()),
             source={key:digest(ROOT/ADAPTER/key) for key in ("resume_agent.py","resume_plan.py","resume_worker.py")},
             arms=rows)
    filename="physics.json" if ADAPTER=="most_resume_20261130" else "physics_align.json"
    (HERE/filename).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="arms"}),flush=True)


if __name__=="__main__":execute()
