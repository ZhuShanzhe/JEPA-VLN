"""Exercise the actual adapter against controlled recovery and native-tool responses."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import evidence_agent
from evidence_agent import InstanceEvidenceAgent,RecoveringRevisitAgent
from pending_picks import mask_signature


def save_before_turn():
    agent=object.__new__(InstanceEvidenceAgent)
    obs=SimpleNamespace(step_count=163,rgb=np.zeros((32,32,3),np.uint8))
    node=SimpleNamespace(iid=4)
    agent._rv_current=(163,"door",None,[(np.array([30,30,101,101]),.74)])
    agent._ev_last_lead_step=None
    agent._rv_bound={}
    agent._rv_raw={}
    agent._last_feed_info={"frame_id":12,"is_keyframe":True}
    agent.client=SimpleNamespace()
    agent._rv_log=lambda *args,**kwargs:None
    capture=[]
    agent._tool_capture_frame=lambda:capture.append(163) or {"frame_id":18}
    with patch.object(evidence_agent,"read_source",return_value=np.full_like(obs.rgb,255)):
        agent._preserve_live_leads(obs,node)
        agent._preserve_live_leads(obs,node)
    assert capture==[163] and list(agent._rv_raw)==[(18,0)]


def refresh_actual_pick():
    agent=object.__new__(InstanceEvidenceAgent)
    source=dict(mask_id=2,centroid=[150,160],bbox=[100,100,200,220],area_frac=.02)
    response=iter([{"error_code":"SOM_CACHE_MISS"},{"candidates":["recovered"]}])
    requested=[]
    agent.client=SimpleNamespace(som_segment=lambda f:({"masks":[dict(source,mask_id=9)]},b""),
                                 pick_segment=lambda f,m:requested.append((f,m)) or next(response))
    agent._last_observation=SimpleNamespace(step_count=11)
    agent._rv_log=lambda *args,**kwargs:None
    req=dict(mask_ids=[2],mask_signatures=[mask_signature(source)],refreshed=False)
    assert agent._pick_with_cache_recovery(18,req)=={"candidates":["recovered"]}
    assert requested==[(18,[2]),(18,[9])]


def report_requires_recovered_evidence():
    agent=object.__new__(InstanceEvidenceAgent)
    agent._ev_pending_evidence={1}
    agent._rv_active=None
    agent._rv_log=lambda *args,**kwargs:None
    agent._inspect=lambda *args,**kwargs:None
    agent._resume_exploration=lambda *args,**kwargs:2
    agent._stamp_pending_outcome=lambda *args:None
    obs,node=SimpleNamespace(step_count=8),SimpleNamespace(iid=1)
    with patch.object(RecoveringRevisitAgent,"_review",return_value=6) as parent:
        agent._bound_evidence=lambda *args:(False,"no_live_link")
        assert agent._review(node,obs)==2 and not parent.called and 1 in agent._ev_pending_evidence
        agent._bound_evidence=lambda *args:(True,"verified_live_link")
        assert agent._review(node,obs)==6 and parent.called and 1 not in agent._ev_pending_evidence


def keep_aligned_depth_and_reject_unsupported_source():
    agent=object.__new__(InstanceEvidenceAgent)
    rec=SimpleNamespace(oid=2,frame_id=9,bbox=[20,20,60,65],point=[0.,0.,2.])
    obs=SimpleNamespace(goal_text="door",step_count=5)
    node=SimpleNamespace(iid=1,observation_ids=[2],text="door")
    rev={"num_submaps":1,"num_loop_closures":0}
    packet={"map_revision":rev,"scale":1.}
    agent.align_R=np.eye(3)
    agent.instance_store=SimpleNamespace(observations={2:rec})
    agent.client=SimpleNamespace(get_frame_points=lambda **_:[{"frame_id":9}],last_frame_snapshot_revision=rev)
    agent._rv_log=lambda *args,**kwargs:None
    agent._reference_visual_match=lambda *args:False
    agent._live_box=lambda *args:None
    live=[]
    agent._preserve_live_leads=lambda *args:live.append(1)
    read=np.zeros((32,32,3),np.uint8)
    with patch.object(evidence_agent,"read_source",return_value=read):
        supported=({"anchor_xyz":[0.,0.,2.]},{"reason":"measured_registered_surface","center_support":9})
        with patch.object(evidence_agent,"source_packet",return_value=supported):
            assert agent._probe_reference(obs,node,packet,[2])==(supported[0],"ok")
        missing=(None,{"reason":"no_depth_linked_to_detection","center_support":0})
        with patch.object(evidence_agent,"source_packet",return_value=missing):
            assert agent._probe_reference(obs,node,packet,[2])==(None,"source_box_lacks_task_category_support")
    assert live==[1]


if __name__=="__main__":
    save_before_turn()
    refresh_actual_pick()
    report_requires_recovered_evidence()
    keep_aligned_depth_and_reject_unsupported_source()
    print("passed: capture before turn, native pick-id recovery, report deferral and release, valid reference preservation")
