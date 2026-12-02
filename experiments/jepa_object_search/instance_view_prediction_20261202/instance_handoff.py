"""Bind each predicted image location to executed motion and the synchronized camera frame."""
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

from instance_agent import InstanceViewAgent, category, valid_box, mark_source
from cue_agent import thumbnail, same_source, usable_box


def sampling_reason(step,previous_action,delta,since):
    if step<16 or step%6==0:return 'periodic'
    if delta is None:return 'first_view'
    if previous_action in (2,3,4,5) and delta>=6:return 'changed_heading'
    if since>=2 and delta>=16:return 'changed_scene'
    return None


def source_support(cue,region):
    if not valid_box(cue) or not valid_box(region):
        return False,0.,0.
    cue,region=np.asarray(cue,float),np.asarray(region,float)
    shared=np.maximum(0,np.minimum(cue[2:],region[2:])-np.maximum(cue[:2],region[:2])).prod()
    in_cue=float(shared/np.prod(region[2:]-region[:2]))
    in_region=float(shared/np.prod(cue[2:]-cue[:2]))
    # Majority of a candidate is supported by the source cue. Partial objects of any size qualify.
    return in_cue>=.5,in_cue,in_region


def choose_bound(hypotheses,*,current_step,actions,reference,source_frame,frame,synced,current_revision,projected):
    if synced!=frame:
        return None,'unbound_rgb'
    if projected is None or np.shape(projected)!=(2,) or not np.isfinite(projected).all():
        return None,'unresolved_source_projection'
    reason='no_prediction_at_executed_horizon'
    for h in reversed(hypotheses):
        if h['step']+len(h['actions'])!=current_step:
            continue
        if h['reference']!=reference or h['source_frame']!=source_frame:
            reason='different_source_observation'
            continue
        observed=[actions.get(i) for i in range(h['step'],current_step)]
        if observed!=[(a,False) for a in h['actions']]:
            reason='unobserved_or_different_motion'
            if any(v and v[1] for v in observed):reason='blocked_motion'
            continue
        b=np.asarray(h['box'],float)
        if not valid_box(b) or not np.isfinite(b).all():
            continue
        if h['revision']==current_revision and current_revision!=(None,):
            return b,'executed_bound_frame'
        # Compare the independently reprojected point with the box in this frame.
        # Only recalibrate across a SLAM revision when both still locate the same region.
        outside=np.maximum(0,np.maximum(b[:2]-projected[0:2],projected[:2]-b[2:]))
        if np.linalg.norm(outside)<=.08 and np.linalg.norm((b[:2]+b[2:])*.5-projected[:2])<=.20:
            return b,'executed_reprojected_after_revision'
        reason='revised_projection_disagrees'
    return None,reason


class BoundInstanceViewAgent(InstanceViewAgent):
    def _review_init(self):
        super()._review_init()
        self._bound_plans=deque(maxlen=48)
        self._observed_actions={}
        self._review_binding=None
        self._deferred_sources=deque(maxlen=48)

    def _advance(self,obs):
        if int(obs.step_count)>0 and obs.previous_action is not None:
            self._observed_actions[int(obs.step_count)-1]=(int(obs.previous_action),bool(self._last_motion_failed))
        result=super()._advance(obs)
        group=self._door
        if group is not None and getattr(group,'source_disagrees',False):
            self._door=None
        return result

    def _metric_frame(self,obs,frame,packet,frames):
        measured=super()._metric_frame(obs,frame,packet,frames)
        group=self._door
        if (not measured or not measured[0] or group is None or group.first is not frame
                or self._pending_door_color is not None or not valid_box(getattr(frame,'roi',None))):
            return measured
        rows,pose,height=measured
        supported=[]
        for row in rows:
            ok,fraction,coverage=source_support(frame.roi,row['native']['bbox'])
            if ok:supported.append(row)
            self._door_event(obs,'instance_initial_support',source_frame=int(frame.frame),admitted=ok,
                candidate_id=row['native']['candidate_id'],fraction_in_cue=fraction,cue_covered=coverage)
        if not supported:
            group.source_disagrees=True
            self._deferred_sources.append(dict(frame_id=frame.frame,step=frame.step,box=tuple(frame.roi)))
            self._door_event(obs,'instance_source_deferred',source_frame=int(frame.frame),
                reason='source_segmentation_spatially_unsupported',cue_box=list(frame.roi))
        return supported,pose,height

    def _remember_unregistered(self,obs):
        step=int(obs.step_count)
        if step and obs.previous_action is not None:
            self._observed_actions[step-1]=(int(obs.previous_action),bool(self._last_motion_failed))
        for fid in list(self._upper_source_pending):
            self._recover_upper_source(obs,fid)
        info=self._last_feed_info or {}
        fid=info.get('frame_id')
        label=category(obs.goal_text)
        if not label or not info.get('is_keyframe') or fid is None or fid==self._rv_last_raw_frame:
            return
        view=thumbnail(obs.rgb)
        delta=None if self._cue_last_view is None else float(np.abs(view-self._cue_last_view).mean())
        trigger=sampling_reason(step,obs.previous_action,delta,step-self._cue_sample_step)
        if trigger is None:return
        self._cue_last_view,self._cue_sample_step,self._rv_last_raw_frame=view,step,fid
        image=cv2.resize(np.asarray(obs.rgb)[...,:3],(518,518),interpolation=cv2.INTER_AREA)
        self._door_event(obs,'cue_detector_sample',source_step=step,frame=int(fid),trigger=trigger)
        try:
            boxes=self._control_vision._boxes(image,label)
        except (OSError,RuntimeError,TimeoutError,EOFError,ValueError,cv2.error) as exc:
            self._rv_log(obs,None,'unregistered_detector_unavailable',reason=type(exc).__name__)
            return
        self._rv_current=(step,label,image,boxes)
        for idx,(b,s) in enumerate(sorted(boxes,key=lambda r:-r[1])[:2]):
            if s<.52 or not usable_box(SimpleNamespace(frame_id=fid,bbox=b)):continue
            box=tuple(map(float,b))
            lead=dict(frame_id=int(fid),step=step,box=box,confidence=float(s))
            self._rv_raw[fid,idx]=lead
            if len(self._rv_raw)>8:
                del self._rv_raw[next(iter(self._rv_raw))]
            self._rv_log(obs,None,'unregistered_visual_cue',confidence=round(float(s),4))
            item=dict(lead,view=view,offered=0,last_offer=-1)
            duplicates=[k for k,o in self._cue_queue.items() if same_source(o,item)]
            if duplicates:
                old=self._cue_queue[duplicates[0]]
                if old['confidence']>=s:continue
                item.update(offered=old['offered'],last_offer=old['last_offer'])
                del self._cue_queue[duplicates[0]]
            self._cue_queue[int(fid),box]=item
            self._door_event(obs,'cue_queued',source_step=step,frame=int(fid),region=box,confidence=float(s))

    def _on_view_forecast(self,meta,reply,ref):
        super()._on_view_forecast(meta,reply,ref)
        if not reply.get('actions') or not self._forecast_reference:return
        first,rows=self._forecast_reference
        actions=list(map(int,reply['actions']))
        for row,entry in zip(rows,reply.get('forecast',())):
            anchor=row['native']['candidate_id']
            for sequence,key in ((actions,'box'),(actions[:1],'next_box')):
                if valid_box(entry.get(key)):
                    self._bound_plans.append(dict(reference=anchor,step=int(meta['step']),actions=sequence,
                        box=entry[key],revision=self._instance_forecast_revision,source_frame=first.frame))

    def _build_decider_input(self,obs,local_map=False):
        state,image=super()._build_decider_input(obs,local_map=local_map)
        live=[item for item in self._deferred_sources if 0<=int(obs.step_count)-item['step']<=26]
        if live:
            state=dict(state,unverified_source_regions=[dict(frame_id=int(r['frame_id']),
                box_518=list(r['box']),source_action=int(r['step'])+1) for r in live[-3:]],
                source_region_status='Unverified location hints. Use a fresh, localized observation before deciding identity.')
        return state,image

    def _review_frame(self,obs,packet,snapshot,rgb,references):
        self._review_binding=(int(packet['frame_id']),int(obs.step_count),packet['map_revision'].get('num_loop_closures'),
                              references[0][0].frame)
        try:return super()._review_frame(obs,packet,snapshot,rgb,references)
        finally:self._review_binding=None

    def _map_projected_selection(self,obs,frame,view,scale):
        binding=self._review_binding
        if frame.selections is not None or not binding or not frame.earlier_rows:
            return super()._map_projected_selection(obs,frame,view,scale)
        row=frame.earlier_rows[0]
        point=(row['point']*scale-view['c2w'][:3,3])@view['c2w'][:3,:3]
        uv=None if point[2]<=.1 else (view['K']@point)[:2]/point[2]/518
        cid=row['native']['candidate_id']
        if uv is None:
            b,method=None,'source_behind_camera'
        else:
            b,method=choose_bound(self._bound_plans,current_step=frame.step,actions=self._observed_actions,
                                 reference=cid,source_frame=binding[3],frame=frame.frame,
                                 synced=binding[0] if frame.step==binding[1] else None,
                                 current_revision=(binding[2],),projected=uv)
        self._door_event(obs,'instance_forecast_binding',method=method,bound_frame=int(frame.frame),
            latest_loop_revision=binding[2],previous_loop_revision=self._instance_forecast_revision,
            actual_projection_center=None if uv is None else uv.tolist())
        if b is None:
            # Force the parent to use a fresh map projection, never an unbound prediction.
            pending=self._instance_forecasts.pop(cid,None)
            try:return super()._map_projected_selection(obs,frame,view,scale)
            finally:
                if pending is not None:self._instance_forecasts[cid]=pending
        meta,overlay=self.client.som_segment(frame.frame)
        src=getattr(self,'_review_reference_rgb',None)
        marked=None if src is None else mark_source(src,row['native']['bbox'])
        frame.selections=self.select_regions(self.vlm,obs,frame.rgb,overlay,meta.get('masks',[]),b*518,marked)
        self._door_event(obs,'instance_region_hint',source_action=frame.step+1,method='forecast',region=b.tolist())
        self._door_event(obs,'door_visual_split',selected=len(frame.selections),color_decisions=[s['white'] for s in frame.selections],
                         by_mask_id=sum(s['mask_id'] is not None for s in frame.selections))
