"""Interface regressions with scripted upper decisions, including non-door targets."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from instance_agent import InstanceViewAgent,InstanceEvidenceAgent
from instance_regions import select


class Upper:
    def __init__(self,reply):
        self.reply=reply
    def encode_rgb(self,im):return b'im'
    def set_trace_context(self,**k):pass
    def chat_json(self,*args,**kwargs):return self.reply


def fixture(goal):
    policy=InstanceViewAgent.__new__(InstanceViewAgent)
    policy._cue_queue={}
    policy._upper_source_pending={}
    policy._pending_door_color=None
    policy._trial=None
    policy._door=None
    policy._jepa_pose={}
    policy._instance_forecasts={}
    policy._last_motion_failed=False
    policy._door_event=lambda *a,**k:None
    obs=NS(goal_text=goal,episode_id='fixture',step_count=3,previous_action=2)
    policy._last_observation=obs
    src=NS(frame=12,step=2,roi=[110,45,125,61],rgb=np.zeros((518,518,3),np.uint8))
    row=dict(native=dict(bbox=src.roi,candidate_id='r'),white='uncertain',count=90)
    return policy,obs,src,row


def run():
    passed=[]
    for goal in ('Find two clocks.', 'Find three brown doors.', 'Find three white doors.'):
        p,obs,src,row=fixture(goal)
        g=NS(start=2,plan=None)
        p._match_remembered_white(obs,g,src,[row],(0.,0.,0.),1.)
        assert p._pending_door_color.references[0][0]==src
        p._pending_door_color=None
        p._match_remembered_white(obs,g,src,[dict(row,white='no')],(0.,0.,0.),1.)
        assert p._pending_door_color is None
        passed.append('tiny and uncertain single reference: '+goal)
    p,obs,src,row=fixture('Find two clocks.')
    p.client=NS(som_segment=lambda frame:({},None))
    with patch.object(InstanceEvidenceAgent,'_tool_pick_segment',return_value=dict(queued=True)):
        p._tool_pick_segment(src.frame,[8],'clock')
    assert src.frame in p._upper_source_pending and not p._cue_queue
    p.client.som_segment=lambda fid:({'masks':[dict(mask_id=8,bbox=[1,2,25,40])]},None)
    obs.step_count+=3
    p._recover_upper_source(obs,src.frame)
    assert len(p._cue_queue)==1 and not p._upper_source_pending
    passed.append('upper pick queued across missing source region')
    r=select(Upper(dict(objects=[dict(mask_id=1,point=[400,500],target_match='no')])),obs,src.rgb,b'',
             [dict(mask_id=1,bbox=[300,400,600,700])],[1,1,20,20])
    assert r[0]['white']=='no'
    p.vlm=Upper(dict(match='no'))
    assert p._review_current_color(obs,src.rgb,dict(native=dict(bbox=[30,20,330,420])))=='no'
    passed.append('wrong requested attribute cannot authorize report')
    g=NS(start=1,plan=None)
    p._match_remembered_white(obs,g,src,[row],(0.,0.,0.),1.)
    pending=p._pending_door_color
    pending.checked={1,2,3,4}
    p._fresh_view=lambda obs:({'frame_id':5,'map_pose':(1.,0.,0.),'scale':1.,'camera_height':1.},None,src.rgb)
    seen=[]
    p._review_frame=lambda *a:seen.append(True)
    p._next_view=lambda *a:3
    assert p._advance(obs)==3 and seen
    passed.append('independent fifth view eligible')
    p._fresh_view=lambda obs:None
    assert p._advance(obs) in (2,3) and len(seen)==1
    passed.append('source persists across asynchronous map wait')
    p._register_picked_candidates=lambda *a:None
    p._tool_commit_candidates=lambda *a:{'duplicate_review':[{'reported':True}]}
    assert not p._stage_matched_doors(obs,src,[row])
    passed.append('unresolved neighbor stays native duplicate review')
    p._tool_commit_candidates=lambda *a:{'instances':[{'instance_id':7,'reported':False}]}
    p._door_confirmed={};p._jepa_reference={}
    p.instance_store=NS(_candidate_to_observation={'r':2},_observation_to_instance={2:7})
    assert p._stage_matched_doors(obs,src,[row]) and 7 in p._jepa_reference
    passed.append('registered instance retains reference for native report checks')
    return passed


if __name__=='__main__':
    print(json.dumps(run()))
