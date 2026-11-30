"""Replay the real REPORT and scan handlers at archived report sites; no GPT calls."""
import json
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from agents.instance_store import InstanceMemory,InstanceNode,ObservationRecord
from reverify_agent import NativeReverifiedSearchAgent
from localized import LocalizedVisualVerifier
sys.path.insert(0,str(Path(__file__).resolve().parent))
from replay import NATIVE,ADAPTED,PANEL,read,Frames,RT

HERE=Path(__file__).resolve().parent


def host(ref,where,visual):
    r=read(ref);p=Path(r["result"]);ep,=read(p)["episodes"]
    a=object.__new__(NativeReverifiedSearchAgent)
    a.client=Frames(RT/"runs"/r["evidence"]["server_run"]/"mapping/diagnostics"/(ep["episode_id"]+"_frames"))
    a.instance_store=InstanceMemory()
    a.output_dir=str(where);a._instance_goal_index={};a._reported_count=0;a._goal_found=set()
    a._last_motion_failed=False;a._events=[];a._paper_decisions=[];a.report_near_dist_m=1.;a._target_count=ep["required_target_count"]
    a._rr_visual=visual;a._review_init()
    a.rng=np.random.default_rng(0);a.stuck_steps=0;a._last_frontier_clusters=[]
    a._review_test_followed=[]
    return a,p,ep


def restore(a,p,ep,claim,previous):
    tr=ep["paper"]["agent_trace"];t=claim["step"];iid=claim["instance_id"]
    decision=next(d for d in tr["decisions"] if d["step"]==t)
    a._paper_decisions.append(decision)
    state=decision["world_state"];target=state["navigation"]["active_target"] or {}
    a.target_instance_id=target.get("id") if target.get("type")=="instance" else None
    a.mode="nav" if a.target_instance_id else "explore";a._scanning=False
    a._last_frontier_step=t
    dist=next((e.get("dist_m") for e in state["instances"] if e["id"]==iid),None)
    a._instance_distance_m=lambda n:dist
    nodes=decision["agent_snapshot"]["instances"]
    for n in nodes:
        obj=a.instance_store.get(n["instance_id"])
        if obj is None:
            obj=InstanceNode(n["instance_id"],n["point"])
            a.instance_store.nodes.append(obj)
        obj.observation_ids=list(n["observation_ids"])
        for oid in obj.observation_ids:
            o=next(x for x in tr["observations"] if x["observation_id"]==oid)
            assert o["step"]<=t
            a.instance_store.observations[oid]=ObservationRecord(oid,[0,0,0],text=o["text"],frame_id=o["frame_id"],
                  step=o["step"],candidate_id=o["candidate_id"],pixel=o["pixel"],bbox=o["bbox"])
    rgb_file=next((p.parent/"agent/vlm_inputs").glob(f"*step-{t}_*current_observation.jpg"))
    obs=SimpleNamespace(episode_id=ep["episode_id"],step_count=t,max_steps=300,goal_text=ep["goal_text"],
          previous_action=previous,rgb=np.asarray(Image.open(rgb_file).convert("RGB")))
    a._last_observation=obs
    return obs


def main():
    dev={r["ordinal"]:r["episode_id"] for r in read(PANEL)["rows"]}
    visual=LocalizedVisualVerifier()
    rows=[]
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            for label,directory in (("native",NATIVE),("adapted",ADAPTED)):
                for ordinal in (1,14,21,32):
                    a,p,ep=host(directory/(dev[ordinal]+".json"),folder,visual)
                    tr=ep["paper"]["agent_trace"];cs={c["step"]:c for c in tr["final_memory"]["report_claims"]}
                    last=None;actions=[]
                    for st in ep["paper"]["steps"]:
                        t=st["step"]
                        if t in cs:
                            c=cs[t];obs=restore(a,p,ep,c,last)
                            # Historical snapshots continue to the next opportunity independently
                            # of this intervention. Clear only an active local manoeuvre, not the ledger.
                            if a._rr_active is not None:
                                s=a._rr_pending[a._rr_active];s.update(seen=[],yaw=0.);a._rr_active=None
                            ret=a._execute_decider_result(obs,SimpleNamespace(action="REPORT_FOUND",target_id=c["instance_id"]),"arrival")
                            actions.append(dict(t=t,action=ret,sent=a._reported_count))
                        else:a._review_feedback(SimpleNamespace(step_count=t,previous_action=last))
                        last=st["action"]
                    rows.append(dict(arm=label,ordinal=ordinal,requests=actions))
            a,p,ep=host(ADAPTED/(dev[1]+".json"),folder,visual)
            c=ep["paper"]["agent_trace"]["final_memory"]["report_claims"][0]
            obs=restore(a,p,ep,c,1)
            # The look directions below were executed by Habitat from this exact archived
            # pose. No intervening translation or map update is injected.
            turns=[]
            hook_calls=[]
            a._verification_view_action=lambda o,n:hook_calls.append(o.step_count) or 2
            for yaw in range(7):
                step=c["step"]+yaw
                obs.step_count=step;obs.previous_action=2 if yaw else 1
                obs.rgb=np.asarray(Image.open(HERE.parent/"claim_visual_20261130c/private_views/adapted/070"/f"yaw{yaw:02d}.jpg").convert("RGB"))
                a._last_frontier_step=step
                a._review_feedback(obs)
                ret=a._report_found(c["instance_id"]) if yaw==0 else a._handle_scan(obs)
                turns.append(ret)
            assert turns[:6]==[2]*6 and a._rr_active is None and len(hook_calls)==6
            assert len(a.instance_store.report_claims)==0 and a._reported_count==0 and a.mode=="explore"
            assert c["instance_id"] in a._rr_pending
            s=a._rr_pending[c["instance_id"]];assert not s["seen"] and s["visual_pending"]
    finally:visual.close()
    output={"native_handler_panel":rows,"clock_70_charged_review_actions":turns[:6],
        "native_exploration_action_after_cap":turns[-1],"attested_geometry_hook_calls":len(hook_calls),
        "original_ledger_after_six_unresolved_views":0,"paid_calls":0}
    (HERE/"native_contract.json").write_text(json.dumps(output,indent=2))
    print(json.dumps(output))


if __name__=="__main__":main()
