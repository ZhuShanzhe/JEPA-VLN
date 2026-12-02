"""Original MOST-Nav vision and registration with short, JEPA-ranked observation movements."""
import copy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from agents.nav_agent import NavAgent

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
for directory in ('door_disambiguation_20261202','relocalization_revisit_20261201','most_live_revisit'):
    sys.path.append(str(ROOT/directory))
from inspection_progress import InspectionProgress
from live_revisit_agent import camera_patch
import sensor_bridge


def usable_box(box):
    a=np.asarray(box,float)
    return a.shape==(4,) and np.isfinite(a).all() and np.all(a[2:]>a[:2])


class NativeRouteAgent(NavAgent):
    max_leg=5

    def _route_state(self,obs):
        key=str(obs.episode_id)
        ledger=getattr(self,'_proposal_queue',None)
        if getattr(self,'_route_episode',None)!=key or getattr(self,'_route_native_session',None) is not ledger:
            self._route_episode=key
            self._route_native_session=ledger
            self._route_progress=None
            self._route_key=None
            self._route_first_action=None
            self._route_used=set()
            self._route_attempt=-1
            self._route_issued_step=-1
            self._route_return=False
            self._route_ledger={}
            self._route_frame_steps={}

    def _route_log(self,obs,event,**fields):
        with (Path(self.output_dir)/'native_route_private.jsonl').open('a') as f:
            f.write(json.dumps(dict(event=event,step=int(obs.step_count),action_number=int(obs.step_count)+1,
                episode=str(obs.episode_id),**fields),default=lambda item:np.asarray(item).tolist())+'\n')

    def _route_source(self,obs):
        node=self.instance_store.get(self.target_instance_id) if self.target_instance_id is not None else None
        if node is not None and not node.reported:
            for oid in reversed(node.observation_ids):
                v=self.instance_store.observations.get(oid)
                if v is None or v.frame_id is None or not usable_box(v.bbox) or not v.candidate_id:continue
                return dict(cid=v.candidate_id,fid=int(v.frame_id),bbox=v.bbox,iid=node.iid,step=v.step)
        if node is not None:return None
        for row in sorted(self._proposal_queue.values(),key=lambda v:-int(v['step'])):
            if (row['status'] not in ('pending','uncertain') or row.get('frame_id') is None
                    or not usable_box(row.get('bbox')) or not row.get('candidate_id')):
                continue
            cid=row['candidate_id']
            if cid in self._route_used:continue
            # A native historical selection may use an old image. Only a new, active
            # decision in this session can turn it into a local observation request.
            if not 0<=int(obs.step_count)-int(row['step'])<=self.max_leg:continue
            oid=self.instance_store._candidate_to_observation.get(cid)
            if oid is not None:continue
            return dict(cid=cid,fid=int(row['frame_id']),bbox=row['bbox'],iid=None,step=row['step'])
        return None

    def _route_inputs(self,obs,src):
        # No observation IDs are sent to this bridge, so it never projects an old
        # target box onto the current view. Only the native camera and map are read.
        blank=SimpleNamespace(observation_ids=(),reported=False)
        packet,reason=sensor_bridge.project_native(self,obs,blank)
        if packet is None:
            packet,reason=sensor_bridge.project_current_after_capture(self,obs,blank)
            if packet is None:return None,reason
        cells=camera_patch(self,packet)
        if cells is None:return None,'clearance_map_unavailable'
        resolved=self.client.resolve_candidates([src['cid']]) or {}
        value=resolved.get('candidates',resolved).get(src['cid'],{})
        point=np.asarray(value.get('point'),float)
        if not value.get('found') or point.shape!=(3,) or not np.isfinite(point).all():
            return None,'no_native_metric_anchor'
        pose=self.client.get_frame_pose(src['fid'])
        if np.shape(pose)!=(4,4) or not np.isfinite(pose).all():return None,'no_native_source_pose'
        revision=packet['map_revision']
        camera_fid=packet['source_frame_id']
        scale=packet['scale']
        if camera_fid==packet['frame_id']:
            camera_pose=self.client.get_frame_pose(camera_fid)
            if np.shape(camera_pose)!=(4,4):return None,'missing_current_camera_pose'
            camera_position=np.asarray(camera_pose)[:3,3]*scale
        else:
            frames=self.client.get_frame_points(stride=6)
            snap=next((f for f in frames if f['frame_id']==camera_fid),None)
            info,raw=self.client.get_frame_image(camera_fid)
            if snap is None or self.client.last_frame_snapshot_revision!=revision or not info.get('found') or not raw:
                return None,'unbound_current_camera_height'
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if image is None:return None,'unbound_current_camera_height'
            try:
                live=sensor_bridge.render(snap,cv2.cvtColor(image,cv2.COLOR_BGR2RGB),scale,self.align_R,live_rgb=obs.rgb)
            except sensor_bridge.MissingGeometry:
                return None,'unbound_current_camera_height'
            camera_position=live[-1][:3,3]
        current=self.client.get_state()
        if any(revision.get(k)!=current.get(k) for k in ('num_submaps','num_loop_closures')):
            return None,'map_revised_during_resolution'
        meta,data=self.client.get_frame_image(src['fid'])
        if not meta.get('found') or not data:return None,'no_native_source_rgb'
        im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if im is None:return None,'no_native_source_rgb'
        im=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),(518,518),interpolation=cv2.INTER_AREA)
        l,t,r,b=np.clip(np.asarray(src['bbox'],float),0,518).astype(int)
        crop=im[t:b,l:r]
        if not crop.size:return None,'native_box_empty'
        source_depth=float(((point-pose[:3,3])@pose[:3,:3])[2]*scale)
        if not np.isfinite(source_depth) or source_depth<=0:return None,'invalid_source_depth'
        x,y,h=packet['map_pose']
        wx,wy,wz=self.align_R@point
        dx,dy=(wx-x)*scale,(wy-y)*scale
        height=float((self.align_R@camera_position)[2])-.19
        anchor=[math.sin(h)*dx-math.cos(h)*dy,wz*scale-height,math.cos(h)*dx+math.sin(h)*dy]
        if not np.isfinite(anchor).all():return None,'invalid_camera_geometry'
        ref=dict(anchors=[anchor],boxes=[[(l+r)/1036,(t+b)/1036,(r-l)/518,(b-t)/518,source_depth]],crops=[crop])
        return (dict(packet,cells=cells),ref),'mapped_source'

    def _route_action(self,obs,slot):
        self._route_state(obs)
        step=int(obs.step_count)
        if self._route_attempt==step:return None
        if self._last_motion_failed:
            if self._route_key is not None:self._route_used.add(self._route_key)
            self._route_progress=self._route_key=None
            return None
        src=self._route_source(obs)
        cid=None if src is None else src['cid']
        if self._route_key!=cid:
            if self._route_key is not None:self._route_used.add(self._route_key)
            self._route_key,self._route_progress=cid,None
            self._route_first_action=None
        if cid is None or cid in self._route_used:return None
        self._route_attempt=step
        remaining=self.max_leg if self._route_first_action is None else self.max_leg-(step-self._route_first_action)
        budget=min(remaining,int(obs.max_steps)-step-1)
        if budget<0 or (budget==0 and self._route_progress is None):
            self._route_used.add(cid)
            return None
        try:
            prepared,reason=self._route_inputs(obs,src)
            if prepared is None:
                self._route_log(obs,'route_fallback',slot=slot,cid=cid,reason=reason)
                return None
            packet,ref=prepared
            epoch=packet['map_revision']['num_loop_closures']
            prefix=None
            if self._route_progress is not None:
                prefix=self._route_progress.resume(step,obs.previous_action,self._last_motion_failed,
                    packet['map_pose'],packet['scale'],epoch,budget)
                if not prefix:
                    self._route_used.add(cid)
                    self._route_progress=None
                    self._route_return=prefix==() and slot=='explore'
                    self._route_log(obs,'route_handoff',cid=cid,arrived=prefix==(),slot=slot)
                    return None
            if not hasattr(self,'_route_channel'):
                from pair_channel import PairChannel
                self._route_channel=PairChannel(worker_path=HERE/'route_worker.py')
            reply=self._route_channel.infer_pair(packet,ref,dict(step=step,remaining=budget,resume=prefix))
            actions=reply.get('actions') or []
            if (not actions or len(actions)>budget or any(a not in (1,2,3) for a in actions)):
                self._route_progress=None
                self._route_used.add(cid)
                self._route_log(obs,'route_fallback',slot=slot,cid=cid,reason=reply.get('reason','invalid_action'))
                return None
        except (RuntimeError,ValueError,OSError,TimeoutError,EOFError,cv2.error) as exc:
            self._route_log(obs,'route_fallback',slot=slot,cid=cid,reason=type(exc).__name__)
            return None
        self._route_progress=InspectionProgress.issued(self._route_episode,src['iid'] or 0,epoch,step,
                            packet['map_pose'],packet['scale'],actions[0],actions[1:])
        if self._route_first_action is None:self._route_first_action=step
        self._route_issued_step=step
        self._route_log(obs,'route_chosen',slot=slot,cid=cid,source_frame=src['fid'],
                source_step=self._route_frame_steps.get(src['fid']),proposal_step=src['step'],observed_bbox=src['bbox'],
                actions=actions,reason=reply['reason'],candidate_count=reply.get('candidates'))
        return int(actions[0])

    def _explore_follow(self,observation):
        self._route_state(observation)
        if self._explore_follower is not None and not self._explore_recovery_stage:
            action=self._route_action(observation,'explore')
            if action is not None:
                self._explore_follower.dead_reckon(action)
                return action
            if self._route_return:
                self._route_return=False
                return self._choose_high_level_target(observation,'world_state_updated')
        return super()._explore_follow(observation)

    def _nav_action(self,observation):
        native=super()._nav_action(observation)
        action,arrived,stuck=native
        if arrived or stuck or action not in (1,2,3) or self._nav_recovery_stage:return native
        chosen=self._route_action(observation,'nav')
        return native if chosen is None else (chosen,False,False)

    def _decider_next(self,observation,event,images=None,state_fn=None):
        result,action=super()._decider_next(observation,event,images=images,state_fn=state_fn)
        if event=='adjustment' and result is not None and result.action in ('MOVE_FORWARD','TURN_LEFT','TURN_RIGHT'):
            chosen=self._route_action(observation,'adjustment')
            if chosen is not None:
                adjusted=copy.copy(result)
                adjusted.action={1:'MOVE_FORWARD',2:'TURN_LEFT',3:'TURN_RIGHT'}[chosen]
                adjusted.steps=1
                return adjusted,chosen
        return result,action

    def _record_and_update(self,observation,action):
        super()._record_and_update(observation,action)
        self._route_state(observation)
        info=self._last_feed_info or {}
        if info.get('is_keyframe') and info.get('frame_id') is not None:
            self._route_frame_steps.setdefault(int(info['frame_id']),int(observation.step_count))
        for cid,row in self._proposal_queue.items():
            status=row.get('status')
            if self._route_ledger.get(cid)==status:continue
            self._route_ledger[cid]=status
            self._route_log(observation,'native_proposal',cid=cid,status=status,source_frame=row.get('frame_id'),
                source_step=self._route_frame_steps.get(row.get('frame_id')),proposal_step=row.get('step'),
                observed_bbox=row.get('bbox'),pixel=row.get('pixel_norm'),reason=row.get('reason'))
        if self._route_issued_step==int(observation.step_count):
            self._route_log(observation,'action_applied',action=int(action))
