"""Native tool integration with deterministic imagery, delayed geometry and recorded model replies."""
import json
from types import SimpleNamespace as S

import cv2
import numpy as np
from cue_queue_agent import NativeCueQueueAgent,local_change,novelty,vggt_rgb


class Mapper:
    def __init__(self,image):
        self.image=image
        self.ready=False;self.picks=[];self.flushes=0
    def get_frame_image(self,fid):
        return {'found':True},self.image
    def som_segment(self,fid):
        return {'found':True,'masks':[dict(mask_id=9,centroid=[300,400],area_frac=.08)]},b'overlay'
    def pick_segment(self,fid,ids):
        self.picks.append((fid,list(ids)))
        if not self.ready:return {'error':'not mapped yet','error_code':'FRAME_NOT_READY'}
        return {'candidates':[dict(candidate_id='native_9',frame_id=fid,mask_id=9,
                                   pixel_norm=[300,400],bbox=[100,80,210,390])]}
    def get_candidate_evidence(self,cid):return {'found':True},b'native-panel'
    def resolve_candidates(self,ids):return {cid:dict(found=True,point=[1,2,3]) for cid in ids}
    def flush_map(self):self.flushes+=1;return {}


def agent(goal='Find all chairs.',verdict='ACCEPT'):
    a=NativeCueQueueAgent.__new__(NativeCueQueueAgent)
    rgb=np.random.default_rng(31).integers(0,256,(192,192,3),np.uint8)
    img=vggt_rgb(rgb)
    a.client=Mapper(cv2.imencode('.png',cv2.cvtColor(img,cv2.COLOR_RGB2BGR))[1].tobytes())
    a._last_observation=S(step_count=0,episode_id='test',goal_text=goal,rgb=rgb)
    a._last_feed_info={'frame_id':51,'is_keyframe':True}
    a._proposal_queue={};a._queued_picks={};a._queued_pick_results=[];a._som_proposed={}
    a._image_goal_mode=False;a._goal_images=[];a._proposal_limit=30
    a._frame_ids_from_feed=lambda:(999,999)
    a._frame_registration_rows=lambda f:([],[])
    a._spot_rejected=lambda f,p:False
    a._registered_spot_at=lambda f,p:None
    a._record_crosshair_evidence=lambda *a:None
    a._record_rejected_spot=lambda *a:None
    a._dup_review_payload=lambda:([],[],0)
    a._log_event=lambda *x:None
    a._ingest_semantic_hits=lambda obs,hits,select:[dict(instance_id=3,frame_id=v['frame_id'],
                                                         candidate_id=v['candidate_id'],reported=False) for v in hits]
    a.instance_store=S(_candidate_to_observation={})
    a.trace=[]
    def chat(prompt,images,trace_kind):
        a.trace.append((trace_kind,images))
        if trace_kind=='native_cue_select':return {'selected':[{'mask_id':9},{'mask_id':-4}]}
        return {'verdict':verdict,'reason':'Candidate panel judgment.'}
    a.vlm=S(enabled=True,set_trace_context=lambda **x:None,chat_json=chat)
    a.events=[]
    a._route_log=lambda obs,event,**fields:a.events.append((event,fields))
    return a


def tick(a,step):
    a._last_observation.step_count=step
    a._process_queued_picks()


def run():
    results=[]
    for task in ('Find all mirrors.','Find any white door.'):
        a=agent(task);tick(a,0)
        assert 51 in a._queued_picks and not a._proposal_queue
        tick(a,1)
        assert len(a.client.picks)==2 and 51 in a._queued_picks and not a._queued_pick_results
        a._last_feed_info.update(frame_id=71)
        a.client.ready=True;tick(a,2)
        assert a.client.picks==[(51,[9])]*3
        assert [k for k,_ in a.trace]==['native_cue_select','native_cue_commit']
        assert [r[0][1] for _,r in a.trace]==[a.client.image]*2
        assert a._proposal_queue['native_9']['status']=='accept' or a._proposal_queue['native_9']['status']=='active'
        assert a._cue_ready_instances=={3} and len(a._queued_pick_results)==1 and not a._queued_picks
        results.append('same_frame_delayed_pick_and_native_accept_'+task.split()[-1])
    for status in ('pending','reject','duplicate_registered','uncertain'):
        a=agent();a.client.ready=True
        a._proposal_queue['native_9']=dict(status=status,frame_id=51,step=0)
        tick(a,0)
        assert a._proposal_queue['native_9']['status']==status and len(a.trace)==1 and not a._cue_ready_instances
        results.append('preserve_existing_'+status)
    a=agent();a.client.ready=True;a._spot_rejected=lambda f,p:True
    tick(a,0);assert not a.client.picks and not a.trace
    results.append('native_rejected_spot_filter')
    a=agent();a.client.ready=True;a._last_observation.rgb[:]=0
    tick(a,0);assert not a.client.picks and not a.trace
    results.append('unmatched_source_rgb')
    a=agent(verdict='UNCERTAIN');a.client.ready=True;tick(a,0)
    assert a._proposal_queue['native_9']['status']=='uncertain' and not a._cue_ready_instances
    results.append('uncertain_not_registered')
    a=agent();a._init_cues()
    other=dict(mask_ids=[17],step=0,query='original job')
    a._queued_picks[51]=other
    a._frame_ids_from_feed=lambda:(None,None)
    tick(a,0);assert a._queued_picks[51] is other and not a.client.picks
    results.append('foreign_queue_never_overwritten')
    a=agent();tick(a,0);a._last_observation.goal_text='different goal';tick(a,1)
    assert not a._queued_picks and not a._proposal_queue and not a._cue_ready_instances
    results.append('changed_task_releases_only_own_queue')
    a=agent();a.client.ready=True;tick(a,0)
    a._last_feed_info['frame_id']=77
    for step in range(1,14):tick(a,step)
    assert len(a.trace)==2
    results.append('stationary_scene_avoids_repeated_queries')
    old=np.zeros((32,32,3),np.int16);current=old.copy();current[:4,:8]=100
    assert novelty(current,[old])<8 and local_change(current,[old])
    assert not local_change(current,[old,current])
    assert not local_change(old+20,[old])
    one=old.copy();one[:4,:4]=200
    assert not local_change(one,[old])
    results.extend(['small_corner_change','known_view_is_not_novel','uniform_exposure','isolated_block'])
    return results


if __name__=='__main__':print(json.dumps(run()))
