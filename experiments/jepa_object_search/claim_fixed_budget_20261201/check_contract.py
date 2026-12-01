"""Reproduce stop and dispatch from archived native agent input. No network VLM."""
from pathlib import Path
import tempfile
import json
from types import SimpleNamespace
from unittest.mock import patch

from fixed_budget import FixedBudgetTurnAgent,FixedBudgetJepaAgent,MatchedTurnAgent,SharedClaimAgent
from check_dispatch import host,restore,LocalizedVisualVerifier,ADAPTED,PANEL,read,RT

HERE=Path(__file__).resolve().parent


def plan_contract(arm,base,folder,case,accepted):
    a=object.__new__(arm);a.output_dir=str(folder);a._target_mode='many';a._target_count=case['quota']
    ref=read(accepted/(case['episode_id']+'.json'))
    ep,=read(Path(ref['result']))['episodes']
    decision=ep['paper']['agent_trace']['decisions'][-1]
    t=ep['steps_taken']-1
    obs=SimpleNamespace(step_count=t,target_mode='many',max_steps=300)
    a._reported_count=len(ep['paper']['agent_trace']['final_memory']['report_claims'])
    a._last_observation=obs
    assert ep['finished_by_agent'] and a._reported_count>=case['quota']>ep['found_count']
    assert base._should_finish(a,obs) is True and a._should_finish(obs) is False
    state=decision['world_state']
    with patch.object(base,'_build_decider_input',lambda _self,o,local_map=False:(state,'original_map')):
        a._reported_count=case['quota']-1
        before,image=a._build_decider_input(obs)
        assert before is state and image=='original_map'
        a._reported_count=case['quota']
        after,image=a._build_decider_input(obs)
        assert after['task']['mode']=='all' and after['task']['expected'] is None
        assert after['task']['goal']==ep['goal_text'] and after['task']['found']==state['task']['found']
        assert after['task']['original_requested_count']==ep['required_target_count']
        assert 'fixed_budget_instruction' not in state['task']
    a._current_aligned_xy=lambda:(0.,0.)
    first,other=[SimpleNamespace(iid=i,point=[x,0.,0.]) for i,x in ((1,1.),(2,2.))]
    a.instance_store=SimpleNamespace(available=lambda:[first,other])
    assert base._ordered_memory_nodes(a)==[]
    assert {n.iid for n in a._ordered_memory_nodes()}=={1,2}

    a._last_frontier_step=t;a._last_frontier_clusters=[{'id':'f0','utility':1.0}]
    calls=[]
    a._clear_current_target=lambda:calls.append('clear')
    a._activate_frontier=lambda ob,c,source:calls.append('activate')
    a._explore_follow=lambda ob:calls.append('follow') or 1
    a._log_event=lambda msg:None
    stop=SimpleNamespace(action='FINISH')
    assert a._execute_decider_result(obs,stop,'world_state_updated')==1 and calls==['clear','activate','follow']
    obs.step_count=299;a._last_frontier_step=299
    assert a._should_finish(obs) is False
    assert a._execute_decider_result(obs,stop,'world_state_updated')==1
    obs.step_count=300
    assert a._should_finish(obs) is True and a._execute_decider_result(obs,stop,'world_state_updated')==0
    # The normal native 0..299 evaluation loop never calls its policy for step 300.
    return dict(old_stop=t,old_claims=case['quota'],old_credited=ep['found_count'],
                native_claim_quota_would_finish=True,fixed_suppressed=True,original_goal_and_map_preserved=True,
                substitute_stop_used_native_frontier_and_follower=True,final_legal_action=1)


def claims_contract(arm,folder,vis,receipt):
    original,path,ep=host(receipt,folder,vis)
    a=object.__new__(arm);a.__dict__.update(original.__dict__);a._review_init()
    a.episode_id=ep['episode_id'];a._target_mode='many'
    # Force a one-claim internal cap in this contract only. Both report sites,
    # native observations and official multi-instance scoring are the original.
    a._target_count=1;a._last_feed_info={};a._action_trace_path=str(path.parent/'agent/action_trace.jsonl')
    tr=ep['paper']['agent_trace'];cs=tr['final_memory']['report_claims'][:2]
    assert all(e['new_targets'] for e in ep['report_events'][:2])
    acts=ep['paper']['steps'];prev=-1;rs=[]
    try:
        for c in cs:
            t=c['step']
            for k in range(prev+1,t):
                a._review_feedback(SimpleNamespace(step_count=k,previous_action=acts[k-1]['action'] if k else None))
            a._paper_decisions=[d for d in tr['decisions'] if d['step']<t]
            obs=restore(a,path,ep,c,acts[t-1]['action']);obs.target_mode='many'
            before=a._reported_count
            r=a._execute_decider_result(obs,SimpleNamespace(action='REPORT_FOUND',target_id=c['instance_id']),'arrival')
            assert r==6 and a._reported_count==before+1 and not a._should_finish(obs)
            rs.append(a._reported_count);prev=t
        n=a.instance_store.get(cs[-1]['instance_id'])
        a.target_instance_id=None;a._instance_distance_m=lambda n:0.
        repeat=a._report_found(n.iid)
        assert repeat!=6 and a._reported_count==len(a.instance_store.report_claims)==2
        return dict(actual_archived_distinct_claims=rs,quota_in_contract=1,already_reported_node_emits=int(repeat),
                    ledger_after_repeat=a._reported_count)
    finally:
        a._control_vision.close()


def main():
    cases={c['ordinal']:c for c in read(PANEL)['rows']}
    mirror=cases[21]
    formal=RT/'pilots/shared_claim_five_20261201/jepa/accepted/second'
    verifier=LocalizedVisualVerifier()
    out={}
    try:
        for arm,base in ((FixedBudgetTurnAgent,MatchedTurnAgent),(FixedBudgetJepaAgent,SharedClaimAgent)):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                out[arm.__name__]=dict(stop=plan_contract(arm,base,folder,mirror,formal),
                    claims=claims_contract(arm,folder,verifier,ADAPTED/(mirror['episode_id']+'.json')))
    finally:
        verifier.close()
    out['paid_calls']=0
    (HERE/'contract.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':
    main()
