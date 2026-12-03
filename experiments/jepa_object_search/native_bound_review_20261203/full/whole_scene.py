"""Evaluate the identity-consistent policy from the original episode start."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parent
BASE=ROOT/"native_pending_dispatch_20261203"
sys.path[:0]=[str(STAGE),str(ROOT/"native_consistent_dispatch_20261203"),str(BASE),str(BASE/"full")]
import episode as shared
from evaluation.main import run_eval
from evaluation.main.evaluator import evaluate


def policy_sources():
    from bound_review_agent import BoundReviewAgent
    from review_transport import attach_review_transport
    from consistent_dispatch_agent import identity_evidence
    assert Path(inspect.getsourcefile(BoundReviewAgent)).resolve()==STAGE/"bound_review_agent.py"
    assert Path(inspect.getsourcefile(identity_evidence)).resolve()==ROOT/"native_consistent_dispatch_20261203/identity_evidence.py"
    assert Path(inspect.getsourcefile(attach_review_transport)).resolve()==BASE/"review_transport.py"
    return BoundReviewAgent,attach_review_transport


def run(folder):
    BoundReviewAgent,attach_review_transport=policy_sources()
    cfg,settings,data,item,expected=shared.scene()
    protocol=json.loads((BASE/"full/full_protocol.json").read_bytes())
    assert all(protocol[k]==v for k,v in expected.items())
    shared.put(folder/"runtime_private.json",dict(run_id=os.environ["NAV_RUN_ID"]))
    env=run_eval.Env(settings)
    try:
        args=SimpleNamespace(**{"log_actions":False,"log_action_limit":100,"save_api_images_dir":None,**cfg})
        agent=run_eval.make_agent("bound_review_agent:BoundReviewAgent",env.action_space,args)
        assert type(agent) is BoundReviewAgent
        attach_review_transport(agent)
        act_original=agent.act
        count=0
        def observe(obs):
            nonlocal count
            assert count==obs.step_count and obs.episode_id==item.episode_id
            if count==0:
                s=agent.instance_store
                status=dict(ordinal=1,proposals=len(agent._proposal_queue),observations=len(s.observations),
                    nodes=len(s.nodes),claims=len(s.report_claims),rgb_sha=shared.rgb_sha(obs.rgb))
                assert status["rgb_sha"]==protocol["initial_rgb_sha256"] and all(status[k]==0 for k in ("proposals","observations","nodes","claims"))
                shared.put(folder/"start_private.json",status)
            action=int(act_original(obs));count+=1
            return action
        agent.act=observe
        try:
            ep,=evaluate(env,data,agent,**{k:cfg[k] for k in shared.KEYS})["episodes"]
            evidence=shared.capture(agent)
        finally:run_eval._close_policy(agent)
    finally:env.close()
    assert not ep["timed_out"] and ep["paper"]["status"]=="ok" and ep["episode_id"]==item.episode_id
    actions=[r["action"] for r in ep["paper"]["steps"]]
    assert len(actions)==count==ep["steps_taken"] and ep["max_steps_budget"]==300 and ep["required_target_count"]==3
    assert [i for i,a in enumerate(actions) if a==6]==[q["step"] for q in ep["report_events"]]
    shared.put(folder/"episode_private.json",ep)
    shared.put(folder/"decision_evidence_private.json",evidence)
    shared.put(folder/"executed_actions_private.json",actions)
    shared.put(folder/"branch.json",dict(accepted=True,gpt_decisions=sum(q["decision_origin"]=="vlm" for q in evidence["decisions"]),
               metrics=shared.metrics(ep),finished_by_agent=bool(ep["finished_by_agent"]),failure_reason=ep["failure_reason"]))


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("folder",nargs="?",type=Path);p.add_argument("--preflight",action="store_true")
    p.add_argument("--check-imports",action="store_true")
    a=p.parse_args()
    if a.check_imports:
        agent,_=policy_sources()
        print("Resolved policy and geometry at exact frozen files",agent.__name__)
    elif a.preflight:
        _,_,_,_,current=shared.scene()
        frozen=json.loads((BASE/"full/full_protocol.json").read_bytes())
        assert all(frozen[k]==v for k,v in current.items())
        old=json.loads((BASE/"full/native_replay_preflight.json").read_bytes())
        assert old["all_actions_identical"] and old["all_report_events_identical"] and old["no_model_requests"]
        for name in ("full_protocol.json","native_replay_preflight.json"):
            source=(BASE/"full"/name).read_bytes()
            if (HERE/name).exists():
                assert (HERE/name).read_bytes()==source
            else:
                with (HERE/name).open("xb") as stream:stream.write(source)
    else:run(a.folder)
