"""Independently replay exact full-episode actions, preserving all original report ancestry."""
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from episode import HERE,ROOT,KEYS,case,evidence,metrics,put,rgb_sha,scene
sys.path[:0]=[str(ROOT/"door_confidence_20261202"),str(ROOT/"native_cue_queue_20261203")]
from audit_live import RecordedActions,environment
from evaluation.main.evaluator import evaluate


def read(p):return json.loads(p.read_bytes())


def audit(token):
    baseline=token=="--preflight"
    cfg,_,_,_,_=scene()
    _,src,native=evidence("native",case(32))
    if baseline:
        original=native
        actions=[s["action"] for s in native["paper"]["steps"]]
    else:
        assert re.fullmatch(r"[a-f0-9]{32}",token)
        d=HERE/"trials"/token
        accepted=d/"accepted.json"
        if accepted.exists():
            assert read(accepted)["result_sha"]==hashlib.sha256((d/"branch.json").read_bytes()).hexdigest()
        else:assert read(d/"quarantine.json")["included_in_scores"] is False
        original=read(d/"episode_private.json");actions=read(d/"executed_actions_private.json")
        startup=read(d/"start_private.json")
        assert startup["ordinal"]==1 and all(startup[k]==0 for k in ("proposals","observations","nodes","claims"))
    env,ds,item=environment(src,native)
    target_ids=list(map(int,item.target_object_ids))
    metadata={};rgb_sigs=[];semantics=[];thumbs=[];vis={}
    initial=read(HERE/"full_protocol.json")["initial_rgb_sha256"]
    class Monitor(RecordedActions):
        def act(self,obs):
            action=super().act(obs)
            rgb=np.asarray(obs.rgb)[...,:3]
            if self.index==1:assert rgb_sha(rgb)==initial
            if baseline:return action
            rgb_sigs.append(rgb_sha(rgb));thumbs.append(cv2.resize(rgb,(48,48),interpolation=cv2.INTER_AREA))
            raw=np.squeeze(env.sim.get_sensor_observations()["semantic"])
            if not metadata:
                scene=env.sim.semantic_scene
                for obj in scene.objects:
                    if obj is None or obj.category is None:continue
                    key=str(obj.id).rsplit("_",1)[-1]
                    if not key.isdigit():continue
                    idx=int(key)
                    if 0<=idx<65535:metadata[str(idx)]=str(obj.category.name())
            converted=cv2.resize(raw.astype(np.float32),(518,518),interpolation=cv2.INTER_NEAREST).astype(np.int32)
            semantics.append(np.where((converted>=0)&(converted<65535),converted,65535).astype(np.uint16))
            if action==6:
                vis[obs.step_count]=[n for n,id in enumerate(target_ids,1) if (raw==id).any()]
            return action
    policy=Monitor(actions)
    try:
        replay,=evaluate(env,ds,policy,**{k:cfg[k] for k in KEYS})["episodes"]
    finally:env.close()
    assert policy.index==len(actions)==replay["steps_taken"] and not replay["timed_out"]
    assert [s["action"] for s in replay["paper"]["steps"]]==actions
    assert (metrics(replay),replay["finished_by_agent"],replay["failure_reason"])==(
            metrics(original),original["finished_by_agent"],original["failure_reason"])
    for field in ("reached_targets","report_events"):
        assert replay[field]==original[field],field
    if baseline:
        put(HERE/"native_replay_preflight.json",dict(all_actions_identical=True,all_report_events_identical=True,
            metrics=metrics(replay),native_finish=bool(replay["finished_by_agent"]),no_model_requests=True))
        print("Verified official physical replay",metrics(replay))
        return
    arr=np.arange(1,len(actions)+1,dtype=np.int32)
    np.savez_compressed(d/"attribution_views_private.npz",actions=arr,semantic_actions=arr,
                        semantic=np.asarray(semantics),thumbnail=np.asarray(thumbs))
    put(d/"attribution_meta_private.json",dict(rgb_sha256=rgb_sigs,semantic_categories=metadata,target_ids=target_ids))
    proof=read(d/"decision_evidence_private.json")
    props={p["candidate_id"]:p for p in proof["proposals"]}
    observes={r["oid"]:r for r in proof["observations"]}
    claims={}
    for c in proof["claims"]:
        claims.setdefault(c["step"],[]).append(c)
    reports=[]
    for event in replay["report_events"]:
        step=event["step"];links=[]
        for claim in claims.get(step,[]):
            for oid in claim["observation_ids"]:
                obs=observes[oid];pr=props.get(obs["candidate_id"],{})
                links.append(dict(oid=oid,cid=obs["candidate_id"],frame=obs["frame_id"],bbox=obs["bbox"],
                                  candidate_frame=pr.get("frame_id"),candidate_bbox=pr.get("bbox")))
        reports.append(dict(action=step+1,credited=[target_ids.index(int(n))+1 for n in event["new_targets"]],
                    false=bool(event["is_false_positive"]),visible_targets_at_report=vis[step],sources=links))
    put(d/"report_binding_private.json",reports)
    summary=dict(included_in_scores=accepted.exists(),physical_replay_verified=True,source_memory_empty=True,
        baseline=metrics(native),tested=metrics(replay),native_end=bool(replay["finished_by_agent"]),
        end_reason=replay["failure_reason"],report_sources=[dict(action=r["action"],official_new=r["credited"],
            false_report=r["false"],target_ordinals_visible=r["visible_targets_at_report"],
            saved_source_observations=len(r["sources"])) for r in reports],
        provider_calls=(read(accepted).get("verified_provider_calls") if accepted.exists() else None))
    put(HERE/("full_result.json" if accepted.exists() else "quarantined_full_diagnostic.json"),summary)
    print(json.dumps(summary))


if __name__=="__main__":audit(sys.argv[1])
