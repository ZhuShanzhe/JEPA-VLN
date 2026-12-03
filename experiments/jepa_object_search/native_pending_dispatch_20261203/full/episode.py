"""Run one original white-door episode from zero and retain its official action/claim evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from habitat.config import read_write
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment, episode_step_budget, evaluate

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parent
sys.path[:0]=[str(STAGE),str(ROOT/"claim_fixed_budget_audit_20261201"),str(ROOT/"door_mask_candidates_20261202")]
from common import case,evidence
from full_episode import metrics

KEYS=("max_steps","threshold","instruction_policy","seed","action_protocol","max_steps_per_target",
      "episode_timeout_seconds","pool_match_threshold")


def put(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
    tmp.replace(path)


def digest(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(4<<20),b""):
            value.update(chunk)
    return value.hexdigest()


def scene():
    _,native_archive,baseline=evidence("native",case(32))
    _,reference,previous=evidence("fixed_jepa",case(32))
    assert baseline["episode_id"]==previous["episode_id"] and hashlib.sha256(baseline["episode_id"].encode()).hexdigest()=="d869d6d600e937e8220fa4e8770a08618663ce87a4ee8fdde83ee1769b75af93"
    cfg=json.loads(native_archive.read_bytes())["manifest"]["arguments"]
    cmp=json.loads(reference.read_bytes())["manifest"]["arguments"]
    for k in (*KEYS,"goal_type","config","scene_root","dataset_dir","legacy_agent_api"):
        assert cfg[k]==cmp[k], k
    assert cfg["threshold"]==.25 and cfg["goal_type"]=="description" and cfg["action_protocol"]=="goat"
    assert cfg["instruction_policy"]=="first" and cfg["seed"]==0 and cfg["legacy_agent_api"] is False
    source=Path(cfg["dataset_dir"])/baseline["episode_id"].split("_ep")[0]
    files=[source/(n+".json") for n in ("episodes","queries","goals")]
    data=run_eval.load_custom_dataset(*map(str,files),goal_type=cfg["goal_type"])
    item,=[i for i in data if i.episode_id==baseline["episode_id"]]
    data.episodes=[item]
    settings=run_eval.load_habitat_config(cfg["config"])
    run_eval.configure_hm3d_scene_root(settings,Path(cfg["scene_root"]))
    run_eval.attach_resolved_scene_paths(data,Path(cfg["scene_root"]))
    with read_write(settings.habitat.simulator):
        settings.habitat.simulator.scene=item.scene_id
    assert episode_step_budget(item,cfg["max_steps"],cfg["max_steps_per_target"])==300
    assert item.target_mode==baseline["target_mode"]=="many" and baseline["required_target_count"]==3
    shown=dict(case=32,episode_sha256=hashlib.sha256(item.episode_id.encode()).hexdigest(),goal_type=cfg["goal_type"],
               target_mode=item.target_mode,required_targets=3,effective_action_budget=300,native_early_finish=True,
               empty_memory_at_start=True,start_action_number=1,provider="apiyi",model="gpt-4o-2024-11-20",
               native_baseline=metrics(baseline),arguments={k:cfg[k] for k in KEYS},
               evaluator_sha256=digest(sys.modules[evaluate.__module__].__file__),
               environment_config_sha256=digest(cfg["config"]),dataset_sha256={p.stem:digest(p) for p in files})
    return cfg,settings,data,item,shown


def rgb_sha(rgb):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(rgb)[...,:3]).tobytes()).hexdigest()


def preflight():
    cfg,settings,data,item,shown=scene()
    env=run_eval.Env(settings)
    try:
        first=_reset_environment(env,item,data)
        shown["initial_rgb_sha256"]=rgb_sha(first["rgb"])
        shown["initial_position_matches_episode"]=bool(np.allclose(env.sim.get_agent_state().position,item.start_position,atol=1e-4))
        assert shown["initial_position_matches_episode"]
    finally:
        env.close()
    if (HERE/"full_protocol.json").exists():
        assert shown==json.loads((HERE/"full_protocol.json").read_bytes())
    else:
        put(HERE/"full_protocol.json",shown)
    print(json.dumps(shown))


def capture(agent):
    store=agent.instance_store
    return dict(decisions=[{k:d.get(k) for k in ("step","output","decision_origin","validation","tools")}
                           for d in agent._paper_decisions],
                proposals=[{k:p.get(k) for k in ("candidate_id","step","frame_id","pixel_norm","bbox","status")}
                           for p in agent._proposal_queue.values()],
                observations=[dict(oid=r.oid,candidate_id=r.candidate_id,frame_id=r.frame_id,step=r.step,
                                   bbox=r.bbox,pixel=r.pixel) for r in store.observations.values()],
                nodes=[dict(iid=n.iid,reported=n.reported,observation_ids=n.observation_ids) for n in store.nodes],
                claims=[c.as_dict() for c in store.report_claims])


def run(folder):
    from pending_dispatch_agent import PendingDispatchAgent
    from review_transport import attach_review_transport
    cfg,settings,data,item,protocol=scene()
    frozen=json.loads((HERE/"full_protocol.json").read_bytes())
    assert all(frozen[k]==v for k,v in protocol.items())
    put(folder/"runtime_private.json",dict(run_id=os.environ["NAV_RUN_ID"]))
    env=run_eval.Env(settings)
    try:
        args=SimpleNamespace(**{"log_actions":False,"log_action_limit":100,"save_api_images_dir":None,**cfg})
        policy=run_eval.make_agent("pending_dispatch_agent:PendingDispatchAgent",env.action_space,args)
        assert type(policy) is PendingDispatchAgent
        attach_review_transport(policy)
        native_act=policy.act
        count=0
        def act(obs):
            nonlocal count
            assert obs.step_count==count and obs.episode_id==item.episode_id
            if not count:
                st=policy.instance_store
                startup=dict(ordinal=1,proposals=len(policy._proposal_queue),observations=len(st.observations),
                    nodes=len(st.nodes),claims=len(st.report_claims),rgb_sha=rgb_sha(obs.rgb))
                assert startup["rgb_sha"]==frozen["initial_rgb_sha256"] and all(startup[k]==0 for k in ("proposals","observations","nodes","claims"))
                put(folder/"start_private.json",startup)
            action=int(native_act(obs))
            count+=1
            return action
        policy.act=act
        try:
            ep,=evaluate(env,data,policy,**{k:cfg[k] for k in KEYS})["episodes"]
            proof=capture(policy)
        finally:
            run_eval._close_policy(policy)
    finally:
        env.close()
    actual=[r["action"] for r in ep["paper"]["steps"]]
    assert not ep["timed_out"] and ep["paper"]["status"]=="ok" and ep["episode_id"]==item.episode_id
    assert ep["max_steps_budget"]==300 and ep["steps_taken"]==len(actual)==count and ep["required_target_count"]==3
    assert [i for i,a in enumerate(actual) if a==6]==[r["step"] for r in ep["report_events"]]
    put(folder/"episode_private.json",ep)
    put(folder/"decision_evidence_private.json",proof)
    put(folder/"executed_actions_private.json",actual)
    put(folder/"branch.json",dict(accepted=True,gpt_decisions=sum(d["decision_origin"]=="vlm" for d in proof["decisions"]),
                                   metrics=metrics(ep),finished_by_agent=bool(ep["finished_by_agent"]),failure_reason=ep["failure_reason"]))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("--prepare",action="store_true");p.add_argument("folder",nargs="?",type=Path)
    a=p.parse_args()
    if a.prepare:preflight()
    else:
        assert a.folder is not None
        run(a.folder)
