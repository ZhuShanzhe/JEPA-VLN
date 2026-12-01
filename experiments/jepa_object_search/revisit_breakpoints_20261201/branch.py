"""Rebuild observable state from an accepted trajectory, then execute a paid short branch."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from omegaconf import OmegaConf
from evaluation.main import run_eval
from evaluation.main.evaluator import (
    _build_agent_observation, _env_action, _episode_prompt, _near_target_ids,
    _reset_environment,
)
from agents.instance_store import InstanceNode, ObservationRecord, ReportClaim

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/d) for d in ("persistent_revisit_20261201","claim_fixed_budget_audit_20261201")]
from persistent_agent import FixedBudgetJepaAgent, PersistentRevisitAgent
from claim_identity import candidate_from_native
from common import case,evidence,read,put

# Zero-based boundaries from the frozen audit, chosen before any new actions are sampled.
PANEL={1:(19,12,"early_clock"),21:(9,15,"opening_mirror"),32:(163,18,"door_cue"),
       14:(111,12,"painting_report"),39:(143,12,"lamp_report")}


def camera(rgb):
    return cv2.resize(np.asarray(rgb)[...,:3],(48,48),interpolation=cv2.INTER_AREA).astype(np.int16)


def distance(a,b):
    return float(np.abs(a-b).mean())


def load_scene(result_file,ep):
    args=read(result_file)["manifest"]["arguments"]
    folder=Path(args["dataset_dir"])/ep["episode_id"].split("_ep")[0]
    data=run_eval.load_custom_dataset(*(str(folder/(k+".json")) for k in ("episodes","queries","goals")),
                                      goal_type=args["goal_type"])
    item,=[e for e in data if e.episode_id==ep["episode_id"]]
    data.episodes=[item]
    cfg=run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg,Path(args["scene_root"]))
    run_eval.attach_resolved_scene_paths(data,Path(args["scene_root"]))
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ("hfov","position","orientation"):sem[k]=rgb[k]
    sem.width=sem.height=320
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.agents.main_agent.sim_sensors["semantic"]=sem
    return run_eval.Env(cfg),data,item


def old_image(folder,fid):
    path=folder/f"rgb_{int(fid):06d}.jpg"
    bgr=cv2.imread(str(path)) if path.is_file() else None
    if bgr is None:
        return None
    return camera(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))


def selected_state(ep,cut):
    trace=ep["paper"]["agent_trace"]
    past=[d for d in trace["decisions"] if d["step"]<=cut and d.get("agent_snapshot",{}).get("instances") is not None]
    snap=past[-1]
    claims=[c for c in trace["final_memory"]["report_claims"] if c["step"]<cut]
    nodes={int(n["instance_id"]):n for n in snap["agent_snapshot"]["instances"]}
    for claim in claims:
        iid=int(claim["instance_id"])
        nodes.setdefault(iid,{"instance_id":iid,"observation_ids":claim["observation_ids"]})
    ids={oid for n in nodes.values() for oid in n["observation_ids"]}
    obs={int(x["observation_id"]):x for x in trace["observations"] if x["observation_id"] in ids and x["step"]<=cut}
    focus=None
    if snap["step"]==cut and (snap.get("output") or {}).get("action")=="REPORT_FOUND":
        focus=int(snap["output"]["target_id"])
    return snap,nodes,obs,claims,focus


def bind_frames(saved,history,folder):
    refs={}
    for fid in {x["frame_id"] for x in saved.values() if x["frame_id"] is not None}:
        rgb=old_image(folder,fid)
        if rgb is None:
            continue
        # Prefer an identical observation flagged as mapped. Never use an
        # unaligned frame simply because its frame number resembles the old one.
        choices=[(distance(rgb,im),step,new) for step,new,im,keyframe in history if keyframe and new is not None]
        if choices:
            error,step,new=min(choices)
            if error<=3:
                refs[fid]=(new,round(error,4),step)
    return refs


def missing_capture_sources(ep,saved,folder,result_path,cut):
    """Use a recorded capture call and its same-step archived RGB for missing frames."""
    needed={r["frame_id"] for r in saved.values()
            if r["frame_id"] is not None and old_image(folder,r["frame_id"]) is None}
    inputs=result_path.parent/"agent/vlm_inputs"
    out={}
    for d in ep["paper"]["agent_trace"]["decisions"]:
        t=int(d["step"])
        if t>=cut:
            continue
        for tool in d.get("tools",[]):
            response=(tool.get("response") or {}).get("result") or {}
            if ((tool.get("request") or {}).get("name")!="capture_frame"
                    or not isinstance(response,dict) or response.get("frame_id") not in needed):
                continue
            frames=sorted(inputs.glob(f"*_step-{t}_*current_observation.jpg"))
            if not frames:
                continue
            bgr=cv2.imread(str(frames[0]))
            if bgr is not None:
                out[t]=(int(response["frame_id"]),camera(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
    return out


def restore(policy,nodes,saved,claims,refs,prefix_actions):
    store=policy.instance_store
    claimed={int(c["instance_id"]):c for c in claims}
    admitted={}
    for oid,r in saved.items():
        ref=refs.get(r["frame_id"])
        if ref is None or not r["pixel"]:
            continue
        out=policy.client.instantiate_pixels(ref[0],[r["pixel"]],normalized=True)
        result=next((x for x in out.get("results",[]) if x.get("found") and x.get("point") is not None),None)
        if result is None:
            continue
        admitted[oid]=ObservationRecord(oid,result["point"],frame_id=ref[0],step=r["step"],
                  text=r["text"],candidate_id=result.get("candidate_id"),pixel=r["pixel"],bbox=r["bbox"])
    for iid,n in nodes.items():
        records=[admitted[oid] for oid in n["observation_ids"] if oid in admitted]
        if not records:
            continue
        newest=max(records,key=lambda r:r.step)
        old=claimed.get(iid)
        node=InstanceNode(iid,newest.point,text=newest.text,frame_id=newest.frame_id,step=newest.step,
                          candidate_id=newest.candidate_id,reported=old is not None,
                          observation_ids=[r.oid for r in records])
        if old:
            node.report_claim_id=old["claim_id"]
        store.nodes.append(node)
        for r in records:
            store.observations[r.oid]=r
            store._observation_to_instance[r.oid]=iid
            if r.candidate_id is not None:store._candidate_to_observation[r.candidate_id]=r.oid
    for old in claims:
        store.report_claims.append(ReportClaim(old["claim_id"],old["instance_id"],old["step"],
                                               [j for j in old["observation_ids"] if j in store.observations]))
    store._next_claim_id=1+max((c["claim_id"] for c in claims),default=0)
    store._next_id=1+max(nodes,default=0)
    store._next_observation_id=1+max(saved,default=0)
    policy._reported_count=len(claims)
    identity=policy._rr_identity
    for old in claims:
        step=int(old["step"])
        node=store.get(old["instance_id"])
        if node is None:
            continue
        identity.native.station=prefix_actions[:step].count(1)
        claim_obs=SimpleNamespace(step_count=step)
        identity.native.record_sent(candidate_from_native(policy,claim_obs,node))
        identity.cross_view.record_sent(policy,claim_obs,node)
    identity.native.station=prefix_actions.count(1)
    return dict(history_claims=len(claims),saved=len(saved),rgb_aligned=len(refs),mapped_observations=len(admitted),
                mapped_instances=len(store.nodes),instance_ids=sorted(n.iid for n in store.nodes))


def prefeed(policy,obs,history):
    # Use the old, common feed during restoration. Catch up the new visual
    # memory from the same saved RGB only after the common checkpoint is verified.
    FixedBudgetJepaAgent._feed_frame(policy,obs)
    policy._last_observation=obs
    policy._target_mode="many"
    policy._target_count=obs.target_count
    info=policy._last_feed_info
    history.append((int(obs.step_count),info.get("frame_id"),camera(obs.rgb),bool(info.get("is_keyframe"))))


def finish_action(policy,obs,action):
    policy._record_and_update(obs,action)
    return int(action)


def run(n,arm,output):
    cut,budget,label=PANEL[n]
    r,path,ep=evidence("fixed_jepa",case(n))
    snap,nodes,saved,claims,focus=selected_state(ep,cut)
    folder=ROOT/"mapping_runtime/runs"/r["evidence"]["server_run"]/"mapping/diagnostics"/(ep["episode_id"]+"_frames")
    captures=missing_capture_sources(ep,saved,folder,path,cut)
    archived=[json.loads(s) for s in (path.parent/"agent/action_trace.jsonl").read_bytes().splitlines() if s]
    world,ds,item=load_scene(path,ep)
    cls=PersistentRevisitAgent if arm=="new" else FixedBudgetJepaAgent
    policy=cls()
    policy.reset()
    first=_reset_environment(world,item,ds)
    prompt=_episode_prompt(item,300,instruction_policy="first",rng=np.random.default_rng(0))
    prior=ep["paper"]["steps"]
    history=[];raw_history=[];recaptured={};prev=None;current=first
    try:
        for t in range(cut):
            assert np.linalg.norm(world.sim.get_agent_state().position-prior[t]["position_before"])<=.002
            obs=_build_agent_observation(current,world,item,prompt,t,300,prev,goal_images=[])
            prefeed(policy,obs,history)
            if t in captures:
                old_frame,rgb=captures[t]
                error=distance(rgb,camera(obs.rgb))
                if error<=3:
                    capture=policy._tool_capture_frame()
                    if capture.get("frame_id") is not None:
                        recaptured[old_frame]=(capture["frame_id"],round(error,4),t)
            if t<16 or t%6==0:
                # The same RGB and frame association are available to both arms;
                # only the new memory consumes these earlier snapshots.
                raw_history.append((obs,dict(policy._last_feed_info)))
            prev=finish_action(policy,obs,prior[t]["action"])
            if prev in (1,2,3,4,5):current=world.step(_env_action(prev))
            else:assert prev==6
        assert np.linalg.norm(world.sim.get_agent_state().position-prior[cut]["position_before"])<=.002
        initial=_build_agent_observation(current,world,item,prompt,cut,300,prev,goal_images=[])
        frame=archived[cut].get("mapping_frame_id")
        ref=old_image(folder,frame) if frame is not None else None
        if ref is None or distance(ref,camera(initial.rgb))>3:
            raise ValueError("archived breakpoint RGB cannot be recovered")
        prefeed(policy,initial,history)
        policy.client.flush_map()
        if not policy.client.wait_idle(timeout=45):raise TimeoutError("map restoration timed out")
        policy._ensure_decision_map_snapshot(initial,force=True)
        refs=bind_frames(saved,history,folder)
        refs.update(recaptured)
        state=restore(policy,nodes,saved,claims,refs,[q["action"] for q in prior[:cut]])
        state["point_map"]=policy._frontier_grid is not None
        state["pose_available"]=policy._current_aligned_xy() is not None
        state["prefix_sha"]=hashlib.sha256(bytes(q["action"] for q in prior[:cut])).hexdigest()
        state["initial_rgb_sha"]=hashlib.sha256(np.ascontiguousarray(initial.rgb).tobytes()).hexdigest()
        state["source_match_sha"]=hashlib.sha256(json.dumps(refs,sort_keys=True).encode()).hexdigest()
        state["recaptured_sources"]=len(recaptured)
        state["focus_restored"]=focus is None or focus in state["instance_ids"]
        needs_geometry=bool(saved) or n!=21
        if (needs_geometry and (not state["point_map"] or not state["pose_available"])) or not state["focus_restored"]:
            raise ValueError("required checkpoint state unavailable "+str({k:v for k,v in state.items() if k!="instance_ids"}))
        if arm=="new":
            temp=policy._last_feed_info
            for old_obs,info in raw_history:
                policy._last_feed_info=info
                policy._remember_unregistered(old_obs)
            policy._last_feed_info=temp
            policy._refresh_cues(initial)
        policy._ensure_caption_task(initial)
        policy._capture_pool_world_anchor(initial)
        policy._review_feedback(initial)
        initial_hint=policy.instance_store.get(focus)
        mode="arrival" if initial_hint is not None else "world_state_updated"
        if initial_hint is not None:
            policy.target_instance_id=focus
            policy.target_point=initial_hint.point
            policy.mode="nav"
        else:
            policy.mode="explore"
        start_paper=len(policy._paper_decisions)
        events=[];targets=set(map(int,item.target_object_ids))
        prior_credit={i for e in ep["report_events"] if e["step"]<cut for i in e["new_targets"]}
        credited=set(prior_credit)
        for i in range(budget):
            step=cut+i
            obs=initial if not i else _build_agent_observation(current,world,item,prompt,step,300,prev,goal_images=[])
            sem=np.asarray(world.sim.get_sensor_observations()["semantic"])
            position=world.sim.get_agent_state().position
            values={oid:int(np.count_nonzero(sem==oid)) for oid in targets}
            near=set(_near_target_ids(position,item.target_object_ids,item.target_positions,.25,world.sim.pathfinder,item.view_points))
            if not i:
                if mode=="arrival":
                    policy.vlm.set_trace_context(episode=str(obs.episode_id),step=step,goal_text=obs.goal_text)
                    _,action=policy._decider_next(obs,mode)
                    if action is None:action=policy._explore_action(obs)
                else:
                    # Let the real new close-range hook get the first opportunity.
                    # The shared old implementation falls through to native exploration.
                    action=policy._explore_action(obs)
                action=finish_action(policy,obs,action)
            else:
                action=int(policy.act(obs))
            assert action in (1,2,3,4,5,6)
            new=near-credited if action==6 else set()
            credited.update(new)
            events.append(dict(step=step,action=action,near=len(near),in_view=sum(px>=103 for px in values.values()),
                               joint=sum(values[oid]>=103 for oid in near),issued_report=action==6,
                               new=len(new),credited_with_pixels=sum(values[oid]>0 for oid in new),
                               false_outside=action==6 and not near))
            if action!=6:current=world.step(_env_action(action))
            prev=action
        calls=policy._paper_decisions[start_paper:]
        assert len(events)==budget
        vals=dict(task=label,ordinal=n,cut=cut,budget=budget,arm=arm,state=state,events=events,
                  gpt_decisions=sum(d["decision_origin"]=="vlm" for d in calls),
                  accepted=True)
        put(output/"branch.json",vals)
    finally:
        world.close()


if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
