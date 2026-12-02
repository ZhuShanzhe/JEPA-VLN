"""Multi-view verification of task-conditioned instance proposals using a predicted location."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'door_cue_schedule_20261202'))
from cue_agent import CueScheduleAgent, category, overlap
from evidence_agent import InstanceEvidenceAgent,read_source,sensor_bridge
from door_pair import changed_view
from door_perception import measure
from instance_regions import mark_source,select,valid_box


class InstanceViewAgent(CueScheduleAgent):
    select_regions=staticmethod(select)

    def _review_init(self):
        super()._review_init()
        self._instance_forecasts={}
        self._instance_poses={}
        self._forecast_reference=None
        self._instance_checked_step=-1
        self._instance_forecast_revision=None
        self._upper_source_pending={}

    def _enqueue(self,obs,fid,box,confidence,origin):
        if not valid_box(box):
            return
        box=tuple(map(float,np.clip(box,0,518)))
        if not valid_box(box):
            return
        key=(int(fid),box)
        if key not in self._cue_queue:
            self._cue_queue[key]=dict(frame_id=int(fid),step=int(obs.step_count),box=box,
                confidence=float(confidence),view=None,offered=0,last_offer=-1)
            self._door_event(obs,'instance_proposal_queued',frame=int(fid),region=box,origin=origin)

    def _tool_pick_segment(self,frame_id,mask_ids,query="",goal_index=None):
        out=super()._tool_pick_segment(frame_id,mask_ids,query,goal_index)
        obs=self._last_observation
        if obs is None or not isinstance(mask_ids,(list,tuple)) or out.get('error'):
            return out
        frame=int(frame_id)
        # Queue explicit upper-model proposals even when their source depth is still pending.
        if out.get('queued') or out.get('proposals') or out.get('repeat'):
            self._upper_source_pending.setdefault(frame,dict(ids=set(),last_try=-100))['ids'].update(mask_ids)
            self._recover_upper_source(obs,frame)
        return out

    def _recover_upper_source(self,obs,frame):
        pending=self._upper_source_pending[frame]
        if int(obs.step_count)-pending['last_try']<3:
            return
        pending['last_try']=int(obs.step_count)
        try:
            meta,_=self.client.som_segment(frame)
        except (EOFError,OSError,TimeoutError,RuntimeError):
            return
        for r in meta.get('masks',[]):
            mid=r.get('mask_id')
            if mid in pending['ids'] and valid_box(r.get('bbox')):
                self._enqueue(obs,frame,np.asarray(r['bbox'])*.518,1.,'upper_pick')
                pending['ids'].discard(mid)
        if not pending['ids']:
            del self._upper_source_pending[frame]

    def _remember_unregistered(self,obs):
        # Reuse the frozen detector, cadence and upper-model summary. Its accepted class proposals
        # also feed the shared review queue when the previous agent only exposed them as hints.
        super()._remember_unregistered(obs)
        for frame in list(self._upper_source_pending):
            self._recover_upper_source(obs,frame)
        step=int(obs.step_count)
        for v in self._rv_raw.values():
            if v['step']==step:
                self._enqueue(obs,v['frame_id'],v['box'],v['confidence'],'detector')

    def _select_frame(self,obs,frame,source_step,roi,previous=None):
        source=super()._select_frame(obs,frame,source_step,roi,previous)
        if source is not None:
            source.roi=roi
            source.selections=[s for s in source.selections if s['white']!='no']
            if not source.selections:
                return None
        return source

    def _inspect(self,obs,requested=None):
        if self._door_busy or not category(obs.goal_text) and not self._cue_queue and self._door is None:
            return InstanceEvidenceAgent._inspect(self,obs,requested=requested)
        self._door_busy=True
        try:
            action=self._advance(obs)
            if action is not None:
                return action
            action=InstanceEvidenceAgent._inspect(self,obs,requested=requested)
            if requested is None and self._door is None:
                self._try_begin(obs)
            return action
        except (OSError, TimeoutError, EOFError, RuntimeError, cv2.error) as exc:
            self._door_event(obs,'instance_review_backend_unavailable',reason=type(exc).__name__)
            # Keep the source; the native navigator can still move while its backend recovers.
            return InstanceEvidenceAgent._inspect(self,obs,requested=requested)
        finally:
            self._door_busy=False

    def _metric_frame(self,obs,frame,packet,frames):
        snap=frames.get(frame.frame)
        if snap is not None:
            view=sensor_bridge.skew_view(snap,packet['scale'],stride=6)
            if view is not None:
                self._instance_poses[frame.frame]=(view['c2w'],view['K'])
        return super()._metric_frame(obs,frame,packet,frames)

    def _match_remembered_white(self,obs,group,source,rows,pose,scale):
        if self._pending_door_color is not None or not rows:
            return []
        plausible=[r for r in rows if r['white']!='no']
        if not plausible:
            return []
        roi=getattr(source,'roi',None)
        row=max(plausible,key=lambda r:(overlap(roi,r['native']['bbox']) if valid_box(roi) else 0,
                                         r['white']=='yes'))
        self._jepa_pose[source.frame]=pose
        self._pending_door_color=SimpleNamespace(references=((source,row,pose),),start=int(obs.step_count),
            group=group,checked=set(),last_check=-1,scans=0,previous_review_pose=None)
        group.plan=None
        self._door_event(obs,'instance_reference_anchored',source_action=source.step+1,
            region=row['native']['bbox'],verdict=row['white'],depth_points=row['count'])
        return []

    def _later_frame(self,obs,group,packet,rows=()):
        if self._pending_door_color is not None or group.first.selections:
            # The upper-model source stays attached until its geometry arrives. No substitution
            # with a different object in an intervening frame.
            return None
        return super()._later_frame(obs,group,packet,rows)

    def _geometry_inputs(self,first,rows,packet,height):
        ref=super()._geometry_inputs(first,rows,packet,height)
        ref['source_rgb']=cv2.resize(first.rgb[...,:3],(518,518),interpolation=cv2.INTER_AREA)
        self._forecast_reference=(first,rows)
        self._instance_forecast_revision=tuple(packet['map_revision'].get(k) for k in ('num_loop_closures',))
        ref['native_anchors']=[(x,y-.19,z) for x,y,z in ref['anchors']]
        first_view=self._instance_poses.get(first.frame)
        live=packet.get('full_view')
        if first_view is not None:
            c2w,K=first_view
            direction=self.align_R@c2w[:3,2]
            ref['source_yaws']=[math.atan2(direction[1],direction[0])]*len(rows)
            ref['source_focal_xy']=np.array([K[0,0],K[1,1]])/518
            ref['source_anchors']=[((r['point']*packet['scale']-c2w[:3,3])@c2w[:3,:3])*[1,-1,1] for r in rows]
        if isinstance(live,dict) and 'K' in live:
            K=live['K']
            ref['focal_xy']=np.array([K[0,0],K[1,1]])/518
            if 'c2w' in live:
                direction=self.align_R@live['c2w'][:3,2]
                ref['camera_pitch']=math.atan2(direction[2],np.linalg.norm(direction[:2]))
        return ref

    def _next_view(self,obs,group,packet,source,rows,height):
        if not hasattr(self,'_door_channel'):
            from instance_view_channel import InstanceViewChannel
            self._door_channel=InstanceViewChannel(observer=self._on_view_forecast)
        return super()._next_view(obs,group,packet,source,rows,height)

    def _on_view_forecast(self,meta,reply,ref):
        sequence=list(map(int,reply.get('actions',())))
        if not sequence or not self._forecast_reference:
            return
        first,rows=self._forecast_reference
        step=int(meta['step'])
        for row,pred in zip(rows,reply.get('forecast',())):
            if not valid_box(pred.get('next_box')) or not valid_box(pred.get('box')):
                continue
            next_box=list(map(float,pred['next_box']))
            terminal=list(map(float,pred['box']))
            cid=row['native']['candidate_id']
            self._instance_forecasts[cid]=(step,sequence[0],next_box,self._instance_forecast_revision)
            self._door_event(self._last_observation,'instance_forecast_issued',issued_action=step+1,
                source_action=first.step+1,reference_action=first.step+1,reference_box=row['native']['bbox'],
                action_sequence=sequence,next_box=next_box,terminal_box=terminal)

    def _map_projected_selection(self,obs,frame,view,scale):
        if frame.selections is not None:
            return
        refs=frame.earlier_rows
        source=frame.earlier_rgb
        if source is None:
            source=getattr(self,'_review_reference_rgb',None)
        ref=refs[0] if refs else None
        reason='unbound'
        roi=frame.roi
        if ref is not None:
            prev=ref['native']['bbox']
            point=(ref['point']*scale-view['c2w'][:3,3])@view['c2w'][:3,:3]
            if point[2]>.1:
                uv=(view['K']@point)[:2]/point[2]
                raw=np.array(prev)
                radius=np.maximum(18,(raw[2:]-raw[:2])*.65)
                projected=np.clip(np.r_[uv-radius,uv+radius],0,518)
                if valid_box(projected):
                    roi=projected
                    reason='map'
            pred=self._instance_forecasts.get(ref['native']['candidate_id'])
            rev=tuple((self._frontier_server_revision or {}).get(k) for k in ('num_loop_closures',))
            if (pred and frame.step==pred[0]+1 and int(obs.step_count)==frame.step
                    and obs.previous_action==pred[1] and not self._last_motion_failed and rev==pred[3]):
                roi=np.asarray(pred[2])*518
                reason='forecast'
            if source is not None:
                source=mark_source(source,prev)
        self._door_event(obs,'instance_region_hint',source_action=frame.step+1,method=reason,region=(np.asarray(roi)/518).tolist())
        meta,overlay=self.client.som_segment(frame.frame)
        frame.selections=self.select_regions(self.vlm,obs,frame.rgb,overlay,meta.get('masks',[]),roi,source)
        self._door_event(obs,'door_visual_split',selected=len(frame.selections),
            color_decisions=[s['white'] for s in frame.selections],by_mask_id=sum(s['mask_id'] is not None for s in frame.selections))

    def _review_frame(self,obs,packet,snapshot,rgb,references):
        # The inherited identity calculation and three-band thresholds remain authoritative.
        self._review_reference_rgb=references[0][0].rgb
        try:
            return super()._review_frame(obs,packet,snapshot,rgb,references)
        finally:
            self._review_reference_rgb=None

    def _review_current_color(self,obs,rgb,row):
        l,t,r,b=np.clip(row['native']['bbox'],0,518).astype(int)
        if min(r-l,b-t)<36 or (r-l)*(b-t)<.012*518**2:
            return 'uncertain'
        image=cv2.resize(rgb[...,:3],(518,518),interpolation=cv2.INTER_AREA)
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=obs.goal_text)
        reply=self.vlm.chat_json(f"Task: {obs.goal_text}. Does the marked object itself satisfy the target category "
            "and requested attributes? Use the unaltered crop. Ignore surroundings and avoid guessing. "
            'Return {"match":"yes|no|uncertain"}.',
            images=[('marked_object',self.vlm.encode_rgb(mark_source(image,(l,t,r,b)))),
                    ('unaltered_crop',self.vlm.encode_rgb(image[t:b,l:r]))],trace_kind='instance_attribute_check')
        result=reply.get('match') if isinstance(reply,dict) else None
        return result if result in ('yes','no','uncertain') else 'uncertain'

    def _advance(self,obs):
        pending=self._pending_door_color
        if pending is None or self._trial is not None:
            return super()._advance(obs)
        step=int(obs.step_count)
        if step-pending.group.start>26:
            self._clear_review()
            return None
        current=self._fresh_view(obs)
        if current is None:
            if pending.scans<2 and not self._last_motion_failed:
                pending.scans+=1
                return 3 if obs.previous_action==2 else 2
            return None
        packet,snapshot,rgb=current
        pending.scans=0
        source,ref,pose=pending.references[0]
        changed=changed_view(pose,packet['map_pose'],packet['scale'])
        last=getattr(pending,'previous_review_pose',None)
        novel=last is None or changed_view(last,packet['map_pose'],packet['scale'])
        forecast=self._instance_forecasts.get(ref['native']['candidate_id'])
        forecast_area=None
        if forecast and forecast[0]==step-1 and forecast[1]==obs.previous_action and not self._last_motion_failed:
            b=np.clip(forecast[2],0.,1.)
            forecast_area=float(np.prod(b[2:]-b[:2]))
        previous_area=getattr(pending,'last_forecast_area',None)
        improved=forecast_area is not None and previous_area is not None and forecast_area>previous_area*1.25
        due=step-pending.last_check>=2 and (novel or improved)
        if changed and due and packet['frame_id'] not in pending.checked:
            pending.checked.add(packet['frame_id'])
            pending.last_check=step
            pending.previous_review_pose=packet['map_pose']
            pending.last_forecast_area=forecast_area
            self._door_event(obs,'instance_view_review',source_action=source.step+1,
                             reason='larger_prediction' if improved else 'new_view')
            candidate=self._review_frame(obs,packet,snapshot,rgb,pending.references)
            if candidate is not None:
                frame,row,current_pose,status=candidate
                self._door_event(obs,'instance_attribute_result',verdict=status,source_action=frame.step+1)
                if status=='yes':
                    self._jepa_pose[frame.frame]=current_pose
                    self._pending_door_color=None
                    return self._handoff(obs,frame,[dict(row,white='yes')])
                if status=='no':
                    self._clear_review()
                    return None
        return self._next_view(obs,pending.group,packet,None,[],packet['camera_height'])

    def _stage_matched_doors(self,obs,source,rows):
        hits=[r['native'] for r in rows]
        self._register_picked_candidates(dict(candidates=hits),obs.goal_text,None)
        query=category(obs.goal_text) or obs.goal_text
        out=self._tool_commit_candidates([dict(candidate_id=h['candidate_id'],verdict='ACCEPT',
                reason='Target attributes and physical identity verified from separate mapped observations.')
                for h in hits],query)
        # Keep unresolved duplicate reviews in the native decision ledger for adjudication.
        found=out.get('instances',[])
        for item in found:
            iid=item.get('instance_id')
            if iid is None or item.get('reported'):
                continue
            self._door_confirmed[iid]=source.step
            for row in rows:
                oid=self.instance_store._candidate_to_observation.get(row['native']['candidate_id'])
                if self.instance_store._observation_to_instance.get(oid)==iid:
                    self._jepa_reference[iid]=(source,row,self._jepa_pose[source.frame])
        self._door_event(obs,'door_pair_native_commit',registered=len(found),
            duplicates=len(out.get('duplicate_review',[])),depth_errors=len(out.get('geometry_rejections',[])))
        return bool(found)

    def _build_decider_input(self,obs,local_map=False):
        state,image=super()._build_decider_input(obs,local_map=local_map)
        if 'door_cross_view_evidence' in state:
            info=state.pop('door_cross_view_evidence')
            state['instance_cross_view_evidence']=dict(matched_instances=info['matched_instances'],
                instruction='Approach the verified same physical instance and check the requested attributes before reporting.')
        return state,image
