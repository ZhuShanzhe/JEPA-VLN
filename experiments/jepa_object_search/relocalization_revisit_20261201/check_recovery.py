"""Regression checks for missing views, verified continuation and rejection paths."""
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import recovery_agent
from inspection_progress import InspectionProgress
from recovery_agent import RecoveringRevisitAgent


def fixture():
    a=object.__new__(RecoveringRevisitAgent)
    a._rv_active={"iid":1,"actions":1,"tilted":False,"recover":False}
    a._rv_view_context=True
    a._rv_attempt=1
    a._rv_cues={}
    a._rv_pitch=0
    a._rr_retry_count=0
    a._rr_retry_turn=None
    a._last_motion_failed=False
    rows=[]
    a._rv_log=lambda obs,iid,event,**args:rows.append((event,args))
    a._rr_saved_route=InspectionProgress.issued("test",1,0,19,(0.,0.,0.),1.,3,(1,2))
    return a,rows


def same_tick():
    a,rows=fixture()
    obs=SimpleNamespace(step_count=20,max_steps=300,episode_id="test",previous_action=3)
    node=SimpleNamespace(iid=1,observation_ids=[1])
    packet=dict(map_revision={"num_loop_closures":0},map_pose=(0.,0.,-math.pi/6),scale=1.)
    a._relocalize=lambda *args:packet
    sent=[]
    a._rr_recovery_channel=SimpleNamespace(infer=lambda _,m:sent.append(m) or
                                         dict(action=1,reason="verify_pose",remaining_actions=[2]))
    with (patch.object(recovery_agent.sensor_bridge,"project_native",return_value=(None,"rgb_pointmap_mismatch")),
          patch.object(recovery_agent,"camera_patch",return_value=np.ones((4,4)))):
        assert a._verification_view_action(obs,node)==1
    assert sent[0]["resume"]==(1,2) and a._rr_saved_route.remaining==(2,)
    assert any(row[0]=="waypoint_resumed" for row in rows)


def gap_and_failure():
    a,_=fixture()
    obs=SimpleNamespace(step_count=20,max_steps=300,episode_id="test",previous_action=3)
    node=SimpleNamespace(iid=1,observation_ids=[1])
    a._relocalize=lambda *args:None
    with patch.object(recovery_agent.sensor_bridge,"project_native",
                      return_value=(None,"current_frame_not_mapped_or_localized")):
        assert a._verification_view_action(obs,node)==2
    route=a._rr_saved_route
    assert route.remaining==(1,2) and route.scans==1
    assert route.resume(21,2,False,(0.,0.,0.),1.,0,5)==(3,1,2)
    assert route.resume(21,2,False,(0.,0.,0.),1.,1,5) is None
    assert route.resume(21,2,False,(.2,0.,0.),1.,0,5) is None
    assert route.resume(21,2,True,(0.,0.,0.),1.,0,5) is None
    assert route.resume(21,2,False,(0.,0.,0.),1.,0,2) is None


if __name__=="__main__":
    same_tick()
    gap_and_failure()
    print(json.dumps(dict(same_step_suffix_preserved=True,only_rotation_while_unlocalized=True,
        resume_after_measured_heading=True,invalid_pose_epoch_contact_or_budget_rejected=True)))
