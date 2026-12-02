"""Positive and negative tests for forecast delivery into the real region-selector entry point."""
from types import SimpleNamespace as NS
import json

import numpy as np
from instance_handoff import BoundInstanceViewAgent,choose_bound,source_support


def main():
    tested=[]
    for label,actions,revision,xy,frame,expected in (
        ('one_step',(2,),3,(.50,.48),70,True),
        ('two_step_endpoint',(1,2),3,(.51,.48),70,True),
        ('map_corrected_but_reprojected',(2,),5,(.5,.48),70,True),
        ('wrong_executed_action',(2,),3,(.5,.48),70,False),
        ('collision',(1,),3,(.5,.48),70,False),
        ('unbound_rgb',(2,),3,(.5,.48),71,False),
        ('reference_same_id_wrong_frame',(2,),3,(.5,.48),70,False),
        ('map_correction_disagrees',(2,),5,(.05,.05),70,False),
    ):
        start=100
        h=dict(reference='ref',source_frame=20,step=start,actions=list(actions),box=[.35,.35,.62,.62],revision=(3,))
        applied={start+i:(a,False) for i,a in enumerate(actions)}
        if label=='wrong_executed_action':applied[start]=(3,False)
        if label=='collision':applied[start]=(1,True)
        v,reason=choose_bound([h],current_step=start+len(actions),actions=applied,reference='ref',frame=frame,
                           source_frame=21 if label=='reference_same_id_wrong_frame' else 20,
                           synced=70,current_revision=(revision,),projected=np.asarray(xy))
        assert (v is not None)==expected,(label,reason)
        tested.append(label)
    p=BoundInstanceViewAgent.__new__(BoundInstanceViewAgent)
    p._review_binding=(70,101,5,23)
    p._observed_actions={100:(2,False)}
    p._bound_plans=[dict(reference='r',source_frame=23,step=100,actions=[2],box=[.35,.35,.65,.65],revision=(4,))]
    p._instance_forecast_revision=(4,)
    p.client=NS(som_segment=lambda fid:({'masks':[]},b''))
    p.vlm=None
    p._door_event=lambda *a,**k:None
    boxes=[]
    p.select_regions=lambda *args:boxes.append(args[5]) or []
    src=NS(step=101,frame=70,selections=None,earlier_rows=[dict(point=np.array([.5,.5,1]),native={'candidate_id':'r','bbox':[12,12,20,25]})],
           rgb=np.zeros((16,16,3),np.uint8))
    p._map_projected_selection(NS(),src,dict(c2w=np.eye(4),K=np.diag([518,518,1])),1.)
    assert np.allclose(boxes[0],np.array([.35,.35,.65,.65])*518)
    tested.append('revised_map_supplies_bound_roi_to_real_selector')
    schedule=[]
    for goal in ('Find three white doors.','Find a clock.','Find a mirror.'):
        p._upper_source_pending={};p._rv_raw={};p._rv_current=None;p._rv_last_raw_frame=None
        p._cue_queue={};p._cue_last_view=None;p._cue_sample_step=-100
        called=[];p._control_vision=NS(_boxes=lambda im,label: called.append(step) or [])
        p._last_motion_failed=False
        for step,br,action in ((30,0,1),(31,10,2),(32,10,3),(33,36,1)):
            obs=NS(goal_text=goal,step_count=step,rgb=np.full((20,20,3),br,np.uint8),previous_action=action)
            p._last_feed_info=dict(is_keyframe=True,frame_id=step)
            p._remember_unregistered(obs)
        schedule.append(called)
    assert schedule==[[30,31,33]]*3
    tested.append('equal_event_sampling_across_white_door_clock_mirror')
    for name,roi,seg,expected in (
        ('tiny_visible_fragment_inside_hint',[50,50,250,250],[65,70,80,95],True),
        ('full_size_mask_agrees',[40,40,280,300],[55,62,278,285],True),
        ('large_wrong_surrounding_mask',[110,100,150,140],[0,0,290,300],False),
        ('adjacent_disjoint_region',[0,10,40,40],[45,10,80,40],False)):
        assert source_support(roi,seg)[0]==expected,name
        tested.append(name)
    print(json.dumps(tested))


if __name__=='__main__':main()
