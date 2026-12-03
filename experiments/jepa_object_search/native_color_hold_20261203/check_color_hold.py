"""Use native proposal and commitment methods with synthetic views and no external API."""
import json
from types import SimpleNamespace as S
from unittest.mock import patch

import cv2
import numpy as np
from color_hold_agent import NativeColorHoldAgent, NativeCueQueueAgent, RouteReceipt, build_appearance_review, decode, encode
from check_cue_queue import agent as fixture, tick
from native_route_agent import NativeRouteAgent, NavAgent


def make(verdict='UNCERTAIN',goal='Find three white chairs.'):
    a=fixture(goal,verdict)
    a.__class__=NativeColorHoldAgent
    a.client.ready=True
    a.client.get_candidate_evidence=lambda cid:({'found':True,'candidate_id':cid,'frame_id':51},
                                                encode(np.full((24,24,3),(0,0,255),np.uint8)))
    a.instance_store.get=lambda i:None
    a._last_observation.max_steps=80
    a._last_observation.previous_action=1
    a._last_motion_failed=False
    a.target_instance_id=None;a.mode='explore'
    a._adjusting=a._scanning=False
    a._explore_recovery_stage=0;a._explore_follower=None;a.decision_loop=None
    a._pending_decision_images=[]
    a._goal_found=set()
    return a


def cases():
    checks=[]
    pic=np.full((240,320,3),(23,180,71),np.uint8)
    pic[80:160,20:120]=(87,159,222)
    source=encode(pic)
    marker=encode(np.full((48,36,3),(0,0,255),np.uint8))
    prompt,imgs,(x,y,X,Y)=build_appearance_review(source,[20,80,119,159],'Find all chairs.','native',None,marker)
    assert imgs[0][1]==source and np.array_equal(decode(imgs[1][1]),pic[y:Y,x:X])
    assert np.ptp(decode(imgs[2][1]),axis=2).max()==0
    assert 'exactly ONE' in prompt and 'not object colors' in prompt
    checks+=['exact_unmarked_source_pixels_including_context','native_locator_grayscale_only','one_instance_per_review']
    for bad in ([-3,30,10,60],[1,2,5,300],[1,2,1,2],None):
        try:build_appearance_review(source,bad,'goal','candidate')
        except ValueError:continue
        raise AssertionError(bad)
    checks+=['wrong_raster_or_empty_box_refuses_crop']
    for status in ('REJECT','UNCERTAIN','ACCEPT'):
        a=make(status);tick(a,0);obs=a._last_observation
        assert a._proposal_queue['native_9']['status']=='pending'
        assert len(a._queued_pick_results)==1
        q=a._queued_pick_results[0]['out']
        assert q['proposals']==[{'candidate_id':'native_9','mask_id':9}]
        assert q['_tool_images'][0][0]=='proposal_native_9' and decode(q['_tool_images'][0][1]).shape[:2]==(412,768)
        assert not a._cue_ready_instances and len(a.trace)==2 and 'native_cue_appearance'==a.trace[-1][0]
        with patch.object(NativeCueQueueAgent,'_build_decider_input',return_value=({},None)):
            state,_=a._build_decider_input(obs)
        assert state['candidate_appearance_advice']['candidates'][0]['advice']==status
        assert a._pending_decision_images[0][0]=='original_color_native_9'
        out=a._tool_commit_candidates([dict(candidate_id='native_9',verdict='ACCEPT',reason='independent native verdict')],obs.goal_text)
        assert out['accepted_count']==1 and a._proposal_queue['native_9']['status'] in ('accept','active'),(out,a._proposal_queue['native_9'])
        assert a._route_source(obs) is None
        checks.append('advisory_'+status.lower()+'_native_can_accept')
    a=make('ACCEPT');tick(a,0);obs=a._last_observation
    assert a._tool_commit_candidates([dict(candidate_id='native_9',verdict='REJECT')],obs.goal_text)['rejected']==['native_9']
    assert a._route_source(obs) is None
    checks.append('advisory_accept_cannot_override_native_rejection')
    a=make();a.client.ready=False;tick(a,0);a._last_feed_info['frame_id']=61
    a.client.ready=True;tick(a,2)
    assert len(a._queued_pick_results)==1 and a._queued_pick_results[0]['frame_id']==51
    assert a._held['native_9']['fid']==51
    checks.append('delayed_registration_same_source_delivered_once')
    a=make();tick(a,0);obs=a._last_observation;obs.step_count=15
    assert NativeRouteAgent._route_source(a,obs) is None and a._route_source(obs)['cid']=='native_9'
    with patch.object(NavAgent,'_explore_follow',return_value=None):
        assert a._explore_follow(obs) is None
    assert 'held_geometry_requested' not in [k for k,v in a.events]
    checks.append('persists_past_previous_expiry_without_dispatch_to_missing_follower')
    calls=[];odometry=[]
    a.decision_loop=S()
    def consult(o,event):
        calls.append(event)
        a._explore_follower=S(dead_reckon=odometry.append)
        return a._explore_follow(o)
    a._choose_high_level_target=consult
    a._route_channel=S(infer_pair=lambda packet,ref,meta:dict(actions=[2],reason='simulated_reply'))
    prepared=(dict(map_revision={'num_loop_closures':0},map_pose=[0.,0.,0.],scale=1.0),{})
    with patch.object(NativeRouteAgent,'_route_inputs',return_value=(prepared,'mapped')):
        assert a._explore_follow(obs)==2
    assert calls==['world_state_updated'] and odometry==[2]
    assert 'held_worker_call' in [k for k,v in a.events] and 'route_chosen' in [k for k,v in a.events]
    checks+=['eligible_cue_delivered_inside_real_frontier_slot','worker_receipt_and_actual_follower_action_once']
    a=make();tick(a,0);obs=a._last_observation;obs.step_count=15
    a.target_instance_id=1;a.instance_store.get=lambda i:S(reported=True)
    assert a._route_source(obs) is None
    a.target_instance_id=None;a._registered_spot_at=lambda f,p:4
    assert a._route_source(obs) is None
    a._registered_spot_at=lambda f,p:None;a._spot_rejected=lambda f,p:True
    assert a._route_source(obs) is None
    a._spot_rejected=lambda f,p:False;obs.goal_text='new goal';assert a._route_source(obs) is None
    obs.goal_text='Find three white chairs.';obs.episode_id='other';assert a._route_source(obs) is None
    checks+=['explicit_reported_target_blocks_fallback','native_duplicate_or_rejected_spot_blocks_held_source',
             'no_cross_goal_or_episode_transfer']
    a=make();tick(a,0);obs=a._last_observation
    a._explore_recovery_stage=1;a._last_motion_failed=True;a.decision_loop=S()
    a._choose_high_level_target=lambda o,e:(_ for _ in ()).throw(AssertionError('unsafe consultation'))
    with patch.object(NavAgent,'_explore_follow',return_value=None):
        assert a._explore_follow(obs) is None
    checks.append('native_collision_recovery_priority')
    assert NativeColorHoldAgent._tool_commit_candidates is NavAgent._tool_commit_candidates
    assert NativeColorHoldAgent._report_found is NavAgent._report_found
    assert NativeColorHoldAgent._tool_pick_segment is NavAgent._tool_pick_segment
    checks.append('unaltered_native_pick_commit_report')
    return checks


if __name__=='__main__':
    verified=cases()
    print(json.dumps(dict(passed=len(verified),checks=verified,paid_calls=0),indent=2))
