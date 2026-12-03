"""One delayed synthetic cue through the deployed policy, CPU worker and native odometry."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from check_color_hold import make, tick
from color_hold_agent import ROOT, ROUTE_DIR
from native_route_agent import NativeRouteAgent, sensor_bridge
import native_route_agent as policy
from layout_memory import OccupancyPatch
from agents import navigator
from pair_channel import PairChannel


def verify():
    agent = make('UNCERTAIN')
    tick(agent, 0)
    obs = agent._last_observation
    obs.step_count = 15
    cid = next(iter(agent._held))
    assert NativeRouteAgent._route_source(agent,obs) is None
    assert agent._route_source(obs)['cid']==cid
    assert agent._explore_follow(obs) is None and not hasattr(agent,'_route_channel')
    # As in the previously verified channel fixture, only sensor and geometry inputs
    # are synthetic. Source binding, route, safety, IPC and the action path are real.
    rev = {'num_loop_closures':0,'num_submaps':3}
    pose=np.eye(4);pose[:3,3]=[2,3,4]
    agent.align_R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    agent.client.resolve_candidates=lambda ids:{'candidates':{cid:{'found':True,'point':[2.1,3.2,5.]}}}
    agent.client.get_frame_pose=lambda f:pose.copy()
    agent.client.get_state=lambda:rev
    view=dict(source_frame_id=83,frame_id=83,scale=2,map_pose=(4,-2,0.),map_revision=rev,
              rgb=np.zeros((192,192,3),np.uint8),depth=np.full((192,192),4.,np.float32))
    cells=np.ones_like(OccupancyPatch(0.,0.,'fixture',0,0).cells)
    agent._recent_frontiers=[];agent._branch_outcomes={};agent.reach_m=.8
    cluster={'path':[[0.,0.],[2.,0.]],'world':[2.,0.],'scale':2.,'key':'fixture'}
    assert agent._activate_frontier(obs,cluster,'fixture')
    follower=agent._explore_follower
    assert isinstance(follower,navigator.PathFollower)
    obs.step_count+=1
    obs.target_mode='all';obs.target_count=None
    agent._paper_steps=[];agent._metric_snapshot={};agent._reported_count=0
    agent._finish_check_action=None;agent.explore_enabled=True
    agent._last_feed_info={'is_keyframe':True,'frame_id':83}
    agent.instance_store._observation_to_instance={}
    agent.pose_free=True;agent.oracle_geometry=False
    ledger=[];trace=[]
    agent.calibrator=SimpleNamespace(record_action=ledger.append)
    agent.gps_estimator=SimpleNamespace(record=lambda f,g:None)
    agent._trace_action=lambda o,a:trace.append(a)
    agent._should_finish=lambda o:False
    for method in ('_feed_frame','_process_queued_picks','_settle_action_outcomes','_capture_goal_images',
                   '_ensure_caption_task','_capture_pool_world_anchor','_periodic_anchor'):
        setattr(agent,method,lambda *args:None)
    try:
        with patch.object(sensor_bridge,'project_native',return_value=(view,'fixture')),patch.object(policy,'camera_patch',return_value=cells):
            action=agent.act(obs)
        chosen=[v for k,v in agent.events if k=='route_chosen']
        applied=[v['action'] for k,v in agent.events if k=='action_applied']
        worker=[v for k,v in agent.events if k=='held_worker_reply']
        invocations=sum(k=='held_worker_call' for k,v in agent.events)
        assert isinstance(agent._route_channel.channel,PairChannel) and agent._route_channel.channel.proc.poll() is None
        assert invocations==len(chosen)==len(worker)==1
        assert chosen[0]['reason']=='frozen_route_utility' and chosen[0]['candidate_count']>0
        assert worker[0]['actions']==chosen[0]['actions'] and chosen[0]['actions'][0]==action
        assert ledger==trace==applied==[action]
        expected=navigator.PathFollower(scale=2.)
        expected.dead_reckon(action)
        odom=[float(follower.x),float(follower.y),float(follower.yaw)]
        np.testing.assert_allclose(odom,[expected.x,expected.y,expected.yaw],rtol=0,atol=1e-10)
        assert np.linalg.norm(odom)>0
        return dict(scope='Synthetic candidate and reachable map; native action output and odometry, no Habitat episode.',
                    old_expiry_steps=agent.max_leg,candidate_age_at_dispatch=obs.step_count,
                    retained_while_no_follower=True,no_worker_before_follower=True,
                    worker_subprocess='PairChannel / CPU',worker_calls=invocations,
                    head_sha256=hashlib.sha256((ROOT/'verification_view_20261130c/private_verification.pt').read_bytes()).hexdigest(),
                    worker_sha256=hashlib.sha256((ROUTE_DIR/'route_worker.py').read_bytes()).hexdigest(),
                    route_reason=chosen[0]['reason'],safe_candidates=chosen[0]['candidate_count'],
                    route=chosen[0]['actions'],first_action_id=action,
                    first_action_name={1:'MOVE_FORWARD',2:'TURN_LEFT',3:'TURN_RIGHT'}[action],
                    native_action_trace_entries=len(trace),native_scale_action_entries=len(ledger),
                    odometry_after_xyz_yaw=dict(x_map_units=odom[0],y_map_units=odom[1],yaw_rad=odom[2]),
                    native_odometry_matches_one_action=True,paid_api_calls=0,real_episode_actions=0)
    finally:
        if hasattr(agent,'_route_channel'):agent._route_channel.close()


if __name__=='__main__':
    result=verify()
    Path(__file__).with_name('held_worker_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
