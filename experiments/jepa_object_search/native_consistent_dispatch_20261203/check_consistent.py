"""No-network integration checks for both the ordinary and the dedicated native-tool entries."""
import json
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch

from consistent_dispatch_agent import ConsistentDispatchAgent,PendingDispatchAgent
from check_consensus import injected,pixels,base_answer,synthetic_mask
from check_dispatch import tick,InstanceMemory


def create():
    mask=synthetic_mask()
    a,_,cid=injected(ConsistentDispatchAgent,pixels(mask,(80,2,13)),mask,base_answer())
    assert a._color_bound(cid)
    a._dup_ledger={}
    a.mode='nav';a.target_instance_id=91;a._adjusting=True
    a.decision_loop=S(max_tool_rounds=15,tools={'commit_candidates':a._tool_commit_candidates,
                                             'resolve_duplicate':a._tool_resolve_duplicate})
    return a,cid


def native_row(cid,**updates):
    return dict(dict(candidate_id=cid,verdict='ACCEPT',reason='diagnostic selected area',
        object_type='match',ownership='selected',category_evidence='diagnostic',visual_cue='selected hinge and leaf boundary',
        other_attributes='none',disagreement='none'),**updates)


def responses(a,rows):
    it=iter(rows)
    def call(prompt,images,trace_kind,system_prompt):
        assert 'Bound pixel evidence' in prompt and 'selected pixels' in prompt and trace_kind=='native_pending_review'
        return {'tool_call':{'name':'commit_candidates','reviews':[next(it)]}}
    a.vlm.chat_json=call


def verify():
    checked=[]
    for verdict,args,success in [
        ('ACCEPT',{},True),
        ('REJECT',dict(object_type='other',disagreement='category'),True),
        ('REJECT',dict(ownership='adjacent_only',disagreement='ownership'),True),
        ('REJECT',dict(disagreement='color_only'),False),
        ('ACCEPT',dict(ownership='adjacent_only'),False),
        ('UNCERTAIN',dict(ownership='uncertain',disagreement='insufficient'),True)]:
        a,cid=create()
        row=native_row(cid,verdict=verdict,**args)
        responses(a,[row,row]);tick(a,1);tick(a,2)
        status=a._proposal_queue[cid]['status']
        assert (status!='pending')==success,(verdict,args,status)
        if success:assert status in (verdict.lower(),'active')
        checked.append('native_'+verdict+'_'+args.get('disagreement','none')+'_'+args.get('ownership','selected'))
    a,cid=create()
    unknown=dict(candidate_id=cid,verdict='REJECT',reason='the name for this shade differs')
    assert a._tool_commit_candidates([unknown])['awaiting_bound_semantic_review']==[cid]
    assert a._proposal_queue[cid]['status']=='pending'
    assert a._tool_commit_candidates([native_row(cid,verdict='REJECT',object_type='other',disagreement='category')])['rejected']==[cid]
    checked.append('ordinary_tool_cannot_override_on_color_and_native_can_reject_wall')
    a,cid=create();a._surface[cid]['raw_hash']='mismatch'
    assert not a._color_bound(cid)
    checked.append('certificate_cannot_cross_source')
    for relation,choice,allowed in [('unknown','NEW',False),('unknown','DUPLICATE',False),
                                   ('same','NEW',False),('distinct','DUPLICATE',False),
                                   ('distinct','NEW',True),('same','DUPLICATE',True)]:
        a,cid=create()
        store=InstanceMemory();a.instance_store=store
        existing=store.create_instance(store.new_observation([0,0,0]))
        incoming=store.new_observation([0.1,0,0],frame_id=51,candidate_id=cid,evidence={'frame_id':51,'pixel_norm':[300,400]})
        oid=incoming.oid
        a._proposal_queue[cid].update(status='duplicate_review',observation_id=oid)
        a._dup_ledger[oid]=dict(observation_id=oid,neighbors=[{'instance_id':existing.iid,'dist_m':.1}],frame_id=51)
        a._record_registered_spot=lambda *args:None;a._bind_goal_index=lambda *args:None
        a._compare=lambda oid,iid:{'relation':relation,'reason':'synthetic_geometry'}
        out=a.decision_loop.tools['resolve_duplicate'](oid,choice,existing.iid if choice=='DUPLICATE' else None)
        node=store.instance_for_observation(oid)
        assert (node is not None)==allowed
        if allowed:
            assert 'error' not in out and (node.iid==existing.iid)==(choice=='DUPLICATE')
        else:
            assert oid in a._identity_rechecks and oid in a._dup_ledger
        checked.append('actual_native_memory_'+choice+'_'+relation)
    a,cid=create();store=InstanceMemory();a.instance_store=store
    n1=store.create_instance(store.new_observation([0,0,0],frame_id=51,candidate_id=cid));n2=store.create_instance(store.new_observation([.1,0,0]))
    a._compare=lambda *args:{'relation':'unknown','reason':'test'}
    assert a._tool_merge_instances(n1.iid,n2.iid).get('error') and len(store.nodes)==2
    checked.append('ordinary_canonical_merge_cannot_bypass')
    for name in ('_report_found','_should_finish','_nav_action','_route_action'):
        if hasattr(PendingDispatchAgent,name):assert getattr(ConsistentDispatchAgent,name) is getattr(PendingDispatchAgent,name)
    checked.append('native_reporting_threshold_and_observation_policy_unchanged')
    return dict(passed=len(checked),checks=checked,paid_calls=0,real_navigation_episodes=0)


if __name__=='__main__':
    result=verify();Path(__file__).with_name('interface_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
