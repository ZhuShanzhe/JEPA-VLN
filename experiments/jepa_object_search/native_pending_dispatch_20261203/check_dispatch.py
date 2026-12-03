"""Exercise the native review handoff with injected images and decisions, never a paid API."""
import json
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch

from pending_dispatch_agent import PendingDispatchAgent,AppearanceConsensusAgent,identity_attachments
from check_consensus import injected,pixels,base_answer,synthetic_mask
from check_color_hold import tick
from agents.instance_store import InstanceMemory
from decision.prompts import build_decider_system
from color_hold_agent import VLMDecisionClient,decode,encode


def begin(choice='ACCEPT'):
    mask=synthetic_mask()
    pic=pixels(mask,(80,2,13))
    a,_,cid=injected(PendingDispatchAgent,pic,mask,base_answer())
    assert ('semantic',cid) in a._dispatch_jobs
    a._dup_ledger={}
    a.mode='nav';a.target_instance_id=91;a._adjusting=True
    a.decision_loop=S(max_tool_rounds=8,tools={'commit_candidates':a._tool_commit_candidates,
                                              'resolve_duplicate':a._tool_resolve_duplicate})
    a.requests=[]
    def ask(prompt,images,trace_kind,system_prompt=None):
        a.requests.append((trace_kind,images,system_prompt))
        return dict(tool_call=dict(name='commit_candidates',reviews=[dict(candidate_id=cid,verdict=choice,reason='native visual judgment')]))
    a.vlm.chat_json=ask
    return a,cid


def verify():
    checked=[]
    for choice in ('ACCEPT','REJECT','UNCERTAIN'):
        a,cid=begin(choice)
        raw=a._dispatch_jobs[('semantic',cid)]['rgb']
        tick(a,1);tick(a,1)
        assert len(a.requests)==1
        kind,imgs,prompt=a.requests[0]
        assert kind=='native_pending_review' and imgs[0][1]==raw and imgs[1][1]==a._surface[cid]['pair']
        assert prompt==build_decider_system(8,image_mode=False,goal=a._last_observation.goal_text)
        assert not a._dispatch_jobs and a._proposal_queue[cid]['status'] in (choice.lower(),'active')
        assert a.target_instance_id==91 and a._adjusting
        checked.append('active_previous_target_does_not_starve_native_'+choice.lower())
    checked+=['source_rgb_mask_pair_and_native_system_prompt_verified','two_polls_same_action_send_once']
    a,cid=begin();a._proposal_queue[cid]['status']='reject';tick(a,1)
    assert not a.requests and not a._dispatch_jobs
    a,cid=begin();a._last_observation.goal_text='a new task';tick(a,1)
    assert not a.requests and a._proposal_queue[cid]['status']=='pending'
    checked+=['already_settled_not_submitted','no_cross_task_submission']
    a,cid=begin()
    a.vlm.chat_json=lambda *a,**k:dict(tool_call=dict(name='commit_candidates',reviews=[dict(candidate_id='another',verdict='ACCEPT',reason='wrong ID')]))
    tick(a,1);tick(a,2);tick(a,3)
    assert a._proposal_queue[cid]['status']=='pending' and not a._dispatch_jobs
    assert [v['reason'] for k,v in a.events if k=='dispatch_disposition'][-1]=='returned_to_native_queue'
    checked.append('cannot_commit_unshown_cid_two_attempts_keep_pending')
    a,cid=begin();a.vlm.chat_json=lambda *args,**kwargs:dict(defer=True)
    tick(a,1);assert a._proposal_queue[cid]['status']=='pending' and not a._dispatch_jobs
    checked.append('native_can_defer')
    a,cid=begin();a.client.resolve_candidates=lambda ids:{cid:{'found':False,'num_points':0}}
    a._schedule_revisit=lambda *args,**kwargs:{}
    tick(a,1)
    event=[v for k,v in a.events if k=='dispatch_disposition'][-1]
    assert event['geometry_rejections'][0]['candidate_id']==cid and not event['instances']
    checked.append('semantic_accept_without_depth_not_an_instance')
    for answer,allowed in [('NEW',True),('DUPLICATE',True),('foreign',False),('missing',False)]:
        a,cid=begin()
        # Seed the real official memory with one neighboring node and a second observation
        # awaiting the official identity tool. No estimated world coordinate is exposed to policy.
        store=InstanceMemory();a.instance_store=store
        existing=store.create_instance(store.new_observation([1,2,3],text='existing'))
        incoming=store.new_observation([1.1,2,3],text='candidate',frame_id=51,candidate_id=cid,
                                       evidence={'frame_id':51,'pixel_norm':[400,450]})
        oid=incoming.oid
        a._proposal_queue[cid].update(status='duplicate_review',observation_id=oid)
        neighbors=[dict(instance_id=existing.iid,dist_m=.1,reported=False)]
        a._dup_ledger[oid]=dict(observation_id=oid,neighbors=neighbors,frame_id=51)
        src=a._dispatch_jobs.pop(('semantic',cid))
        a._enqueue(a._last_observation,'identity',cid,51,0,src['goal'],dict(oid=oid,ix=src['ix'],neighbors=neighbors,
            provided={f'dup_new_obs{oid}':src['rgb'],f'dup_existing_{existing.iid}':a._surface[cid]['pair']}))
        a._bind_goal_index=lambda *args:None;a._record_registered_spot=lambda *args:None
        def identify(prompt,images,trace_kind,system_prompt=None):
            assert trace_kind=='native_pending_identity'
            return dict(tool_call=dict(name='resolve_duplicate',observation_id=oid,
                        decision='NEW' if answer=='NEW' else 'DUPLICATE',
                        duplicate_of=None if answer=='NEW' else existing.iid if answer=='DUPLICATE' else 99))
        a.vlm.chat_json=identify
        if answer=='missing':
            a._dispatch_jobs[('identity',cid)]['provided'].pop(f'dup_existing_{existing.iid}')
            a._tool_view_instance=lambda *args,**kwargs:None
        tick(a,1)
        node=store.instance_for_observation(oid)
        assert (node is not None)==allowed
        if allowed:
            assert (node.iid==existing.iid)==(answer=='DUPLICATE') and oid not in a._dup_ledger
        checked.append('native_identity_'+answer.lower())
    src=begin()[0].client.image
    with patch.dict('os.environ',{'NAV_VLM_MAX_IMAGES':'4'}):
        stacked=identity_attachments([('new',src)]+[(str(i),src) for i in range(4)],list(range(4)))
        assert len(stacked)==2 and decode(stacked[1][1]).shape[1]==2*decode(src).shape[1]
    checked.append('all_four_native_neighbors_fit_native_image_budget')
    for name in ('_tool_report_found','_report_found','_should_finish','_route_action','_nav_action'):
        if hasattr(AppearanceConsensusAgent,name):assert getattr(PendingDispatchAgent,name) is getattr(AppearanceConsensusAgent,name)
    checked.append('native_termination_report_and_motion_unchanged')
    return dict(passed=len(checked),checks=checked,paid_calls=0,real_navigation_episodes=0)


if __name__=='__main__':
    out=verify()
    Path(__file__).with_name('interface_checks.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
