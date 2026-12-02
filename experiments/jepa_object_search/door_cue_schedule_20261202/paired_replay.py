"""Inject the same recorded sensors into the deployed cue methods; stop at review ingress."""
import json
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'door_mask_candidates_20261202'))
from candidate_agent import MaskCandidateAgent
from cue_agent import CueScheduleAgent
from paired_inputs import PRIVATE, START, recording, lines
from persistent_agent import usable_box

FIRST, LAST = 229, 233


def load_frames():
    feeds = json.loads((PRIVATE/'feeds.json').read_bytes())
    outputs = json.loads((PRIVATE/'detections.json').read_bytes())
    frames = {}
    for key,feed in feeds.items():
        number = int(key)
        rgb = cv2.cvtColor(cv2.imread(str(PRIVATE/f'{number}.png')),cv2.COLOR_BGR2RGB)
        obs = SimpleNamespace(step_count=number-1,previous_action=feed['previous_action'],rgb=rgb,
                              goal_text='Find exactly three white doors.',max_steps=300)
        boxes = [(np.asarray(r['xyxy'],dtype=float),r['score']) for r in outputs[key]]
        frames[number] = (obs,feed,boxes)
    return frames


def latest_handoff():
    _,trace=recording()
    rows=[r for r in lines(trace.with_name('persistent_revisit.jsonl')) if r['step']==213]
    pair,=[r for r in rows if r['event']=='door_confidence_scores']
    regions,=[r['regions'] for r in rows if r['event']=='door_mask_depth' and r['source_step']==213]
    assert pair['nominated']==1 and len(pair['scores'])==1 and len(regions)==2
    return regions[np.argmax(pair['scores'][0])]


class FixedDriver:
    """Only detector I/O, map readiness and the paid split receiver are stubbed."""
    def __init__(self,cls,frames):
        self.frames=frames
        self.new=cls is CueScheduleAgent
        self.sampled=[]
        self.submitted=[]
        self.accepted={}
        self.events=[]
        self.flushes=[]
        policy=cls.__new__(cls)
        self.policy=policy
        policy._rv_raw={}
        policy._rv_last_raw_frame=None
        policy._rv_current=None
        policy._door_attempted=set()
        policy._door=None
        policy._door_busy=False
        policy._door_cooldown=-1
        policy.instance_store=SimpleNamespace(observations={},get=lambda iid:None)
        policy.client=SimpleNamespace(flush_map=lambda:self.flushes.append(self.n))
        policy._control_vision=SimpleNamespace(_boxes=self.boxes)
        policy._rv_log=lambda obs,iid,event,**data:self.events.append((obs.step_count+1,event,data))
        policy._select_frame=self.select
        if self.new:
            policy._init_cue_schedule()
            policy._pick_source_ready=lambda lead:True

    def boxes(self,image,label):
        assert label=='door'
        obs,_,output=self.frames[self.n]
        expected=cv2.resize(obs.rgb,(518,518),interpolation=cv2.INTER_AREA)
        assert np.array_equal(expected,image)
        self.sampled.append(self.n)
        return output

    def select(self,obs,frame_id,source_step,box):
        source,feed,_=self.frames[source_step+1]
        assert frame_id==feed['frame_id']
        self.submitted.append((obs.step_count+1,source_step+1,tuple(box)))
        return SimpleNamespace(frame=frame_id,step=source_step,rgb=source.rgb,selections=[],candidates=None)

    def feed(self,n):
        self.n=n
        obs,feed,_=self.frames[n]
        self.policy._last_feed_info=feed
        self.policy._remember_unregistered(obs)
        self.accepted[n]=[item['box'] for item in self.policy._rv_raw.values()
                          if item['step']==obs.step_count]

    def at_cut(self):
        # Same observed trajectory before action 229, same prior report. Start without any unreviewed
        # pre-window cues in both arms, isolating recognition opportunities in the five new images.
        for n in range(START,FIRST):
            self.feed(n)
            if n==214:
                policy=self.policy
                if self.new:
                    obs,feed,_=self.frames[n]
                    src=SimpleNamespace(frame=feed['frame_id'],step=obs.step_count,rgb=obs.rgb)
                    policy._store_cooldown(obs,src,[dict(native=dict(bbox=latest_handoff()))])
                else:
                    policy._door_cooldown=213+25
        self.policy._rv_raw.clear()
        if self.new:
            self.policy._cue_queue.clear()
        self.sampled.clear()
        self.events.clear()

    def run(self,available):
        self.at_cut()
        for n in range(FIRST,LAST+1):
            self.feed(n)
            if available and self.policy._door is None:
                self.policy._try_begin(self.frames[n][0])
        if not available:
            # The downstream consumer was busy until 239; stop adding new observations at 233.
            # This tests whether a real candidate survives the original global cooldown.
            self.n=239
            self.policy._try_begin(self.frames[239][0])
        return self


def iou(a,b):
    a,b=np.array(a,float),np.array(b,float)
    inter=float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    return inter/max(1.,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)


def score(driver,truth):
    sampled=driver.sampled
    opportunities=[]
    for number in range(FIRST,LAST+1):
        _,_,boxes=driver.frames[number]
        for target,box in truth[str(number)].items():
            if (number,int(target)) not in ((229,3),(230,3),(231,3),(231,5),(232,5),(233,5)):
                continue
            eligible = [b for b,conf in sorted(boxes,key=lambda v:-v[1])[:2]
                        if conf>=.52 and usable_box(SimpleNamespace(frame_id=0,bbox=b))]
            hits = [iou(b,box) for b in driver.accepted.get(number,[])]
            queued = [iou(data['region'],box) for n,event,data in driver.events
                      if event=='cue_queued' and n==number]
            opportunities.append(dict(action=number,target=int(target),
                                      detector_called=number in sampled,accepted_box_iou=round(max(hits,default=0),4),
                                      queued_box_iou=round(max(queued,default=0),4) if driver.new else None,
                                      if_sampled_best_eligible_iou=round(max((iou(b,box) for b in eligible),default=0),4)))
    submitted=[]
    for n,source,box in driver.submitted:
        target_ious={key:round(iou(box,gt),4) for key,gt in truth[str(source)].items()}
        submitted.append(dict(review_action=n,source_action=source,target_box_ious=target_ious))
    return dict(sampled_actions=sampled,opportunities=opportunities,submitted_to_split=submitted)


def boundary_checks(frames):
    def produce():
        drv=FixedDriver(CueScheduleAgent,frames)
        drv.at_cut()
        for n in range(FIRST,232):
            drv.feed(n)
        agent=drv.policy
        assert len(agent._cue_queue)==1
        lead=next(iter(agent._cue_queue.values()))
        assert lead['step']+1==231
        return drv,agent,lead

    def store_record(agent,frame_id,box,source_frame,source_box):
        pointer=SimpleNamespace(frame_id=frame_id,bbox=box)
        agent.instance_store=SimpleNamespace(_candidate_to_observation={10:11},_observation_to_instance={11:12},
              get=lambda iid:SimpleNamespace(observation_ids=[11]),observations={11:pointer})
        src=SimpleNamespace(frame=source_frame,step=213,rgb=frames[214][0].rgb)
        agent._store_cooldown(frames[214][0],src,[dict(native=dict(bbox=source_box,candidate_id=10))])

    def review(drv,n):
        drv.n=n
        drv.policy._try_begin(frames[n][0])

    results={}
    drv,agent,lead=produce()
    # Known native IID observed from the current mapping frame in the same region.
    store_record(agent,lead['frame_id'],lead['box'],275,latest_handoff())
    review(drv,231)
    assert not drv.submitted and not agent._cue_queue
    results['same_native_id_observation_suppressed']=True

    drv,agent,lead=produce()
    # Same source frame, two different regions. This controls the local cooldown.
    other_box=(340,60,510,500)
    store_record(agent,lead['frame_id'],other_box,lead['frame_id'],other_box)
    review(drv,231)
    assert len(drv.submitted)==1
    results['different_region_of_same_frame_sent_during_cooldown']=True

    drv,agent,lead=produce()
    agent._pick_source_ready=lambda current:False
    for n in range(231,245):
        review(drv,n)
    assert lead['offered']==0 and not drv.submitted and drv.flushes
    agent._pick_source_ready=lambda current:True
    review(drv,245)
    assert [(n,s) for n,s,b in drv.submitted]==[(245,231)]
    results['delayed_mapping_source_age_14_sent_on_first_eligible_slot']=True

    drv,agent,lead=produce()
    agent._door=object()
    for n in range(231,245):
        review(drv,n)
    assert lead['offered']==0 and not drv.submitted
    agent._door=None
    review(drv,245)
    assert [(n,s) for n,s,b in drv.submitted]==[(245,231)]
    results['busy_source_age_14_sent_on_first_eligible_slot']=True

    drv,agent,lead=produce()
    receiver=agent._select_frame
    agent._select_frame=lambda *args:None
    with patch('cue_agent.read_source',return_value=None):
        review(drv,231)
    assert len(agent._cue_queue)==1 and lead['offered']==0
    agent._select_frame=receiver
    review(drv,232)
    assert [(n,s) for n,s,b in drv.submitted]==[(232,231)]
    results['source_rgb_temporarily_missing_retried']=True

    drv,agent,lead=produce()
    agent._select_frame=lambda *args:None
    with patch('cue_agent.read_source',return_value=frames[231][0].rgb):
        review(drv,231)
    assert not agent._cue_queue and any(
        event=='cue_no_selected_region' for _,event,_ in drv.events)
    results['explicit_no_region_with_source_rgb_not_retried']=True
    # Exercise the true upper lifetime edge for a candidate that remained unselected.
    drv,agent,lead=produce()
    lead['offered']=12
    lead['last_offer']=230
    review(drv,232)
    assert not drv.submitted and not agent._cue_queue and any(
        event=='cue_expired_after_eligible_slots' for _,event,_ in drv.events)
    results['unselected_after_12_available_slots_expires']=True
    return results


def main():
    os.umask(0o077)
    frames=load_frames()
    runs={mode:{key:FixedDriver(cls,frames).run(available) for key,cls in
                [('previous',MaskCandidateAgent),('revised',CueScheduleAgent)]}
          for mode,available in [('available',True),('unavailable_until_action_239',False)]}
    # Labels are read only after both policies have completed all decisions.
    truth=json.loads((PRIVATE/'truth_for_scoring.json').read_bytes())
    result={mode:{key:score(driver,truth) for key,driver in pair.items()} for mode,pair in runs.items()}
    assert all(pair['previous']['sampled_actions']==[229] and not pair['previous']['submitted_to_split']
               for pair in result.values())
    for key,result_for_mode in result.items():
        print(key,json.dumps(result_for_mode['revised']))
    result['boundary_controls']=boundary_checks(frames)
    print('boundary',result['boundary_controls'])
    result['protocol']={
        'revised_policy_sha256':hashlib.sha256((HERE/'cue_agent.py').read_bytes()).hexdigest(),
        'previous_policy_sha256':hashlib.sha256((ROOT/'door_mask_candidates_20261202/candidate_agent.py').read_bytes()).hexdigest(),
        'detector_cache_sha256':hashlib.sha256((PRIVATE/'detections.json').read_bytes()).hexdigest(),
        'step_numbers':'One-based original pre-action RGB; observations 214-228 warm the detector schedule.',
        'breakpoint':'Clear unreviewed pre-229 cues in both arms; seed the 214 handoff and the appropriate cooldown.',
        'controls':'Exact same RGB and detector. Map readiness is controlled. Stop at the first call to the region-selection receiver.',
        'match_metric':'2-D IoU against Habitat semantic boxes after policy replay; not used by the policy.',
        'counting':'Six original opportunities in five images involve two target instances; repeated views are not new instances.'
    }
    (HERE/'paired_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
