"""Run official methods and verify that only the applied action advances odometry."""
import ast
import inspect
import json
import textwrap
from types import SimpleNamespace as S
from unittest.mock import patch

import numpy as np
from native_route_agent import NativeRouteAgent,NavAgent
from decision.agent_loop import DecisionResult


def run_act(mode):
    a=NativeRouteAgent.__new__(NativeRouteAgent)
    a.mode='nav' if mode=='nav' else 'explore'
    a.follower=None
    records=[];motion=[]
    follower=S(anchor_frame=10,dead_reckon=motion.append)
    a._explore_follower=None if mode=='nav' else follower
    if mode=='nav':a.follower=follower
    a._route_action=lambda obs,slot:3
    a._last_feed_info={'frame_id':10,'is_keyframe':True}
    a._last_motion_failed=False;a._adjusting=mode=='adjustment'
    a._adjust_start_frame_id=10;a._adjust_leveling=False;a._adjust_steps=0;a.adjust_max_steps=4
    a._adjust_repeat_remaining=0;a._adjust_repeat_total=0;a._adjust_context_images=[];a._adjust_pitch_steps=0
    a._adjust_turn_streak=0;a._adjust_last_turn=None
    a._paper_steps=[];a._nav_recovery_stage=a._explore_recovery_stage=0
    a._metric_snapshot={};a._reported_count=0;a.target_instance_id=None
    a._scanning=False;a._metric_replan_required=False;a._finish_check_action=None;a.vlm=None
    for method in ('_feed_frame','_process_queued_picks','_settle_action_outcomes','_capture_goal_images',
                   '_ensure_caption_task','_capture_pool_world_anchor','_periodic_anchor','_trace_adjustment_execution',
                   '_log_event','_paper_warn'):
        setattr(a,method,lambda *x,**k:None)
    a._should_finish=lambda o:False
    a._record_and_update=lambda o,action:records.append(action)
    a._explore_action=lambda o:a._explore_follow(o)
    obs=S(previous_action=None,step_count=4,episode_id='x',target_mode='all',target_count=None,goal_text='Find all chairs.')
    origin=DecisionResult('MOVE_FORWARD',steps=3)
    with patch.object(NavAgent,'_nav_action',return_value=(1,False,False)),patch.object(NavAgent,'_decider_next',return_value=(origin,1)):
        applied=a.act(obs)
    assert applied==3 and motion==[3] and records==[3],(mode,applied,motion,records)
    assert origin.action=='MOVE_FORWARD' and origin.steps==3
    if mode=='adjustment':assert a._adjust_steps==1 and not a._adjust_repeat_remaining
    return [int(applied),len(records),len(motion)]


def main():
    methods=('act','_tool_propose_candidates','_tool_pick_segment','_register_picked_candidates',
             '_process_queued_picks','_tool_commit_candidates','_report_found','_build_decider_input',
             '_adjustment_action','_execute_decider_result','_should_finish')
    for name in methods:assert getattr(NativeRouteAgent,name) is getattr(NavAgent,name),name
    movement=ast.parse(textwrap.dedent(inspect.getsource(NavAgent._nav_action)))
    assert not any(isinstance(v,ast.Attribute) and v.attr=='dead_reckon' for v in ast.walk(movement))
    actual={mode:run_act(mode) for mode in ('explore','nav','adjustment')}
    a=NativeRouteAgent.__new__(NativeRouteAgent)
    obs=S(episode_id='x',step_count=6,max_steps=300,previous_action=2)
    a._route_state(obs);a.target_instance_id=None
    a._proposal_queue={}
    a.instance_store=S(_candidate_to_observation={},get=lambda _:None)
    assert a._route_source(obs) is None
    row=dict(candidate_id='m',frame_id=29,bbox=[0,20,60,65],step=4,status='pending')
    a._proposal_queue['m']=row
    assert a._route_source(obs)['cid']=='m'
    for status in ('uncertain','reject','geometry_rejected','duplicate_registered'):
        row['status']=status
        assert (a._route_source(obs) is not None)==(status=='uncertain')
    row['status']='pending'
    a.instance_store._candidate_to_observation['m']=2
    assert a._route_source(obs) is None
    a.target_instance_id=1;a.instance_store.get=lambda _:S(reported=True)
    assert a._route_source(obs) is None
    a._route_log=lambda *args,**kw:None
    a.target_instance_id=None;a.instance_store._candidate_to_observation.clear()
    a._last_motion_failed=False
    a._route_inputs=lambda o,s:(None,'no_native_geometry')
    assert a._route_action(obs,'explore') is None and not hasattr(a,'_route_channel')
    a._route_used.add('m')
    a._proposal_queue=dict(a._proposal_queue)
    a._route_state(obs)
    assert not a._route_used and a._route_key is None
    print(json.dumps(dict(native_methods_inherited=list(methods),applied_ledgers=actual,
          originals_preserved=True,no_external_anchor_or_segmentation=True)))


if __name__=='__main__':main()
