"""Offline adapter checks using accepted camera records and native report dispatch."""
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from persistent_agent import PersistentRevisitAgent

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"claim_fixed_budget_audit_20261201"),str(ROOT/"report_reverify_20261130c")]
from common import CASES,case,evidence,receipt_for
from check_native import host,restore
from reverify_agent import ReportReverifyMixin
from agents.instance_store import InstanceMemory,InstanceNode,ObservationRecord


def build_agent(receipt,folder):
    old,path,ep=host(receipt,folder,SimpleNamespace())
    a=object.__new__(PersistentRevisitAgent)
    a.__dict__.update(old.__dict__)
    del a._rr_visual
    a._review_init()
    a.episode_id=ep["episode_id"]
    a._last_feed_info={}
    a._target_mode="many"
    a._explore_follower=None
    a._opening_active=None
    a.vlm=SimpleNamespace(encode_rgb=lambda arr:tuple(arr.shape))
    a._search_needed=lambda obs: True
    a._stamp_pending_outcome=lambda *args:None
    return a,path,ep


def record_test(folder):
    a,path,ep=build_agent(receipt_for("fixed_jepa",case(1)),folder)
    try:
        rows=ep["paper"]["agent_trace"]["observations"]
        row=next(r for r in rows if r["bbox"] and min(np.diff(np.asarray(r["bbox"]).reshape(2,2),axis=0)[0])>=12)
        node=InstanceNode(1,[0.,0.,0.],text="clock",observation_ids=[row["observation_id"]])
        rec=ObservationRecord(row["observation_id"],row["point"],frame_id=row["frame_id"],bbox=row["bbox"],step=row["step"])
        a.instance_store.nodes=[node]
        a.instance_store.observations[rec.oid]=rec
        a.target_instance_id=node.iid
        a.mode="nav"
        a._instance_distance_m=lambda node:.5
        obs=SimpleNamespace(episode_id=ep["episode_id"],step_count=rec.step,max_steps=300,goal_text=ep["goal_text"])
        a._refresh_cues(obs)
        before=a._rv_cues[1]
        a.mode="explore"
        obs.step_count+=1
        a._refresh_cues(obs)
        assert a._rv_cues[1] is before and rec.oid in before.observation_ids
        a._bound_evidence=lambda *args:(False,"unclear")
        a._verification_view_action=lambda *args:3
        action=a._inspect(obs)
        assert action==3 and a._rv_active["actions"]==1
        assert a._inspect(obs) is None and len(a._rv_used)==1
        assert a.instance_store.count_reported()==0
        obs.step_count+=1
        a._bound_evidence=lambda *args:(True,"same_instance")
        a._choose_high_level_target=lambda obs,event:a._rv_vlm_hint+1
        assert a._inspect(obs)==2 and a._rv_active is None
        assert a._rv_vlm_hint is None and before.next_try>obs.step_count
        return dict(remembered_across_mode_change=True,proactive_turn=action,repeated_step_charged_once=True,
                    confirmed_returns_to_upper_model=True,native_ledger_still_empty=True)
    finally:
        a._control_vision.close()


def replay_claims(n,folder):
    c=case(n)
    ref,path,ep=evidence("fixed_jepa",c)
    raw=receipt_for("fixed_jepa",c)
    a,_,_=build_agent(raw,folder)
    claims={r["step"]:r for r in ep["paper"]["agent_trace"]["final_memory"]["report_claims"]}
    out=[]
    try:
        for report in ep["report_events"]:
            t=report["step"]
            a.instance_store=InstanceMemory()
            a._rv_cues.clear()
            a._rv_bound.clear()
            a._reported_count=0
            obs=restore(a,path,ep,claims[t],ep["paper"]["steps"][t-1]["action"] if t else None)
            a._refresh_cues(obs)
            node=a.instance_store.get(claims[t]["instance_id"])
            good,why=a._bound_evidence(obs,node)
            hint,_=a._arrival_hint(obs,node) if not good else (None,None)
            # Exercise the real adapter gate. Fixed stub isolates the upstream REPORT
            # action and avoids an online mapper or GPT call in an archived snapshot.
            a._inspect=lambda *args,**kw:2
            with patch.object(ReportReverifyMixin,"_review",return_value=6):
                act=a._review(node,obs)
            assert act==(2 if hint else 6)
            assert a._reported_count==0 and not a.instance_store.report_claims
            out.append(dict(action=t+1,official_new=len(report["new_targets"]),
                            outside=not report["near_targets"],binding=why,
                            evidence_bound=good,held_for_contradiction=bool(hint)))
        return out
    finally:
        a._control_vision.close()


def witnessed_activation(folder):
    a,_,ep=build_agent(receipt_for("fixed_jepa",case(1)),folder)
    try:
        rgb=np.full((518,518,3),155,np.uint8)
        b=np.asarray([70.,80.,170.,185.])
        node=InstanceNode(1,[0.,0.,0.],text="clock",observation_ids=[1])
        rec=ObservationRecord(1,[0.,0.,0.],frame_id=5,bbox=b,step=6)
        a.instance_store.nodes=[node]
        a.instance_store.observations[1]=rec
        ok,data=cv2.imencode(".jpg",rgb);assert ok
        a.client.get_frame_image=lambda _:({"found":True},data.tobytes())
        a._last_feed_info={"frame_id":5}
        a._control_vision._boxes=lambda image,label:[(b,.92)]
        obs=SimpleNamespace(episode_id=ep["episode_id"],step_count=7,max_steps=300,goal_text=ep["goal_text"],rgb=rgb)
        a._last_feed_info["is_keyframe"]=True
        a._remember_unregistered(obs)
        assert len(a._rv_raw)==1 and a._reported_count==0
        a._refresh_cues(obs)
        assert not a._rv_raw
        assert a._bound_evidence(obs,node)[0]
        a._stamp_pending_outcome=lambda *args:None
        with patch.object(ReportReverifyMixin,"_review",return_value=6) as downstream:
            assert a._review(node,obs)==6 and downstream.call_count==1
        assert 1 not in a._rv_cues
        node.reported=False
        a._refresh_cues(obs)
        a._rv_bound={(7,1):(False,"uncertain")}
        a._arrival_hint=lambda *args:({"verified_contradiction":True},None)
        a._inspect=lambda *args,**kw:3
        with patch.object(ReportReverifyMixin,"_review",return_value=6) as downstream:
            assert a._review(node,obs)==3 and not downstream.called
        return dict(bound_passes=True,corroborated_contradiction_held=True,
                    unregistered_cue_retained_then_merged=True)
    finally:
        a._control_vision.close()


def early_mirror(folder):
    a,path,ep=build_agent(receipt_for("fixed_jepa",case(21)),folder)
    try:
        steps=[json.loads(line) for line in (path.parent/"agent/action_trace.jsonl").read_bytes().splitlines()]
        records=[]
        for t in range(8,12):
            expected=steps[t]
            fid=expected["mapping_frame_id"]
            meta,raw=a.client.get_frame_image(fid)
            assert meta["found"] and raw
            image=cv2.cvtColor(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
            a._last_feed_info={"frame_id":fid,"is_keyframe":expected["mapping"]["is_keyframe"]}
            a._remember_unregistered(SimpleNamespace(step_count=t,rgb=image,goal_text=ep["goal_text"]))
            _,_,_,boxes=a._rv_current
            records.append(dict(action=t+1,peak_detector=round(max((s for _,s in boxes),default=0.),3),
                                cues_retained=len(a._rv_raw)))
        assert a._reported_count==0 and not a.instance_store.nodes
        return records
    finally:
        a._control_vision.close()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as f:
        folder=Path(f)
        if sys.argv[1:]==["--early-mirror"]:
            print(json.dumps(dict(early_mirror=early_mirror(folder))))
        elif len(sys.argv)>1:
            n=int(sys.argv[1])
            events=replay_claims(n,folder)
            print(json.dumps(dict(task=CASES[n],events=events),ensure_ascii=False))
        else:
            print(json.dumps(dict(queue=record_test(folder),known_match_reaches_native_dispatch=witnessed_activation(folder))))
