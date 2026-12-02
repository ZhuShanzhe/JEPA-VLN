"""No-API checks of candidate handling and independent-view budget."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tiered_agent import TieredDoorAgent, operating_thresholds

HERE=Path(__file__).resolve().parent


def make_test():
    cfg=operating_thresholds()
    agent=TieredDoorAgent.__new__(TieredDoorAgent)
    agent._tiers=cfg
    agent._trial=agent._pending_door_color=None
    agent._discarded=set()
    agent._probe=False
    agent._proposals=[]
    agent._last_motion_failed=False
    agent._jepa_pose={}
    events=[]
    registered=[]
    agent._door_event=lambda obs,event,**kwargs:events.append((event,kwargs))
    agent._handoff=lambda obs,source,rows:registered.append((source.frame,rows))
    agent._next_view=lambda *args:2
    agent._review_current_color=lambda *args:'yes'
    obs=SimpleNamespace(step_count=6,max_steps=300,previous_action=2)
    group=SimpleNamespace(start=5,plan=None)
    ref=SimpleNamespace(frame=1,step=3)
    seed=SimpleNamespace(frame=2,step=5)
    pose=lambda n:(0.,0.,math.radians(n))
    prior_pose,seed_pose=pose(0),pose(30)
    prior=dict(native=dict(candidate_id=1,bbox=[100,60,230,400]),point=np.array([0.,0.,.8]),white='yes')
    row=dict(native=dict(candidate_id=2,bbox=[130,60,250,400]),point=np.array([.1,0.,.8]),white='yes')
    revision=dict(num_frames=25,num_submaps=1,num_loop_closures=0)

    class Mapper:
        def get_state(self):
            return revision

        def resolve_candidates(self,ids):
            return {i:dict(found=True,point=[.05*i,0,.8],depth_std=.07,num_points=100) for i in ids}

    agent.client=Mapper()

    def pair(score,candidate=None):
        r=row if candidate is None else candidate
        scores={1:dict(scores=[score])}
        return agent._resolve_spatial(obs,ref,[prior],prior_pose,seed,[r],seed_pose,1.,scores,False)

    def offer():
        assert not pair(.54)
        assert len(agent._proposals)==1
        agent._offer(obs,group,agent._proposals)
        assert agent._trial is not None

    def observe(angle,frame,score):
        obs.step_count+=1
        view_pose=pose(angle)
        new=dict(native=dict(candidate_id=frame,bbox=[124,58,275,402]),point=np.array([.12,0.,.8]),
                 white='uncertain',count=100,spread=.08)
        packet=dict(frame_id=frame,map_pose=view_pose,scale=1.,map_revision=revision,camera_height=1.3)
        rgb=np.zeros((518,518,3),np.uint8)
        agent._fresh_view=lambda obs:(packet,{},rgb)
        agent._metric_frame=lambda obs,source,p,s:([new],view_pose,1.3)
        agent._match_frame=lambda obs,old,oldrows,oldpose,source,rows,pose,scale,identity_only:(
            agent._resolve_spatial(obs,old,oldrows,oldpose,source,rows,pose,scale,
                                   {1:{'scores':[score]}},identity_only))
        agent._advance(obs)

    return agent,events,registered,pair,offer,observe


def main():
    agent,_,_,pair,_,_=make_test()
    cfg=agent._tiers
    assert not pair(math.nextafter(cfg.low,0.)) and not agent._proposals
    assert not pair(math.nextafter(cfg.high,0.)) and len(agent._proposals)==1
    assert len(pair(cfg.high))==1
    agent,events,registered,pair,offer,observe=make_test()
    assert not pair(.10) and not agent._proposals
    assert len(pair(.99))==1 and agent._trial is None
    wrong=dict(native=dict(candidate_id=2),point=np.array([0.,0.,.8]),white='no')
    assert not pair(.99,wrong)
    offer()
    observe(31,3,.99)
    assert agent._trial.review.attempts==0
    observe(65,4,.91)
    assert agent._trial is None and len(registered)==1
    assert events[-1][0]=='door_confidence_review_done'
    agent,events,registered,pair,offer,observe=make_test()
    offer()
    for angle,frame in [(65,4),(105,5),(145,6)]:
        observe(angle,frame,.4)
    assert agent._trial is None and not registered
    assert events[-1]==('door_confidence_review_done',dict(reason='review_limit',views=3))
    result=dict(tested_high=cfg.high,just_below_high_opens_review=True,at_high_direct=True,
                just_below_low_filtered=True,low_filtered=True,high_direct=True,high_wrong_color_blocked=True,
                repeated_pose_skipped=True,middle_passed_after_one=True,unconfirmed_expired_after_three=True)
    (HERE/'interface_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
