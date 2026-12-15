"""Carry one source-bound uncertain instance through learned view selection and native reinspection."""
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'native_color_authority_20261203'))
import color_authority_agent  # Establish the frozen policy's dependency order before the view worker.
sys.path.append(str(ROOT/'instance_view_prediction_20261202'))
from instance_view_channel import InstanceViewChannel
from consistent_dispatch_agent import _geometry
from frame_binding import same_live_rgb, vggt_rgb
from native_route_agent import InspectionProgress, camera_patch, sensor_bridge

ERRORS = (ValueError, KeyError, RuntimeError, TimeoutError, EOFError, OSError, cv2.error, np.linalg.LinAlgError)


class RevisitRouteMixin:
    revisit_max_moves = 5
    revisit_start_window = 10
    revisit_review_window = 16

    def _revisit_init(self, obs):
        owner=(str(obs.episode_id),obs.goal_text,id(self._proposal_queue))
        if getattr(self,'_revisit_owner',None)!=owner:
            self._revisit_owner=owner
            self._revisit_jobs={}
            self._revisit_seen=set()
            self._revisit_new_frames=set()
            self._revisit_step=-1

    def retain_revisit(self, obs, job, points):
        self._revisit_init(obs)
        cid=job['cid'];fid=job['fid']
        row=self._proposal_queue.get(cid,{})
        s=self._surface.get(cid,{})
        mask=s.get('mask')
        key=(cid,fid,job['mask_id'],job['digest'])
        if (key in self._revisit_seen or fid in self._revisit_new_frames or
                (str(obs.episode_id),obs.goal_text)!=(job['episode'],job['goal']) or
                row.get('frame_id')!=fid or s.get('fid')!=fid or s.get('mid')!=job['mask_id'] or
                s.get('raw_hash')!=job['digest'] or not isinstance(mask,np.ndarray) or mask.dtype!=bool or
                mask.shape!=(518,518) or not mask.any()):return False
        box=np.asarray(row.get('bbox'),dtype=float)
        if box.shape!=(4,) or not np.isfinite(box).all() or not np.all(box[2:]>box[:2]):return False
        self._revisit_seen.add(key)
        self._revisit_jobs[cid]=dict(cid=cid,fid=fid,mid=s['mid'],digest=s['raw_hash'],bbox=box.tolist(),
            source_step=job['step'],step=int(obs.step_count),phase='route',moves=0,progress=None,
            reviews={},last_reason=None)
        self._route_log(obs,'revisit_retained',cid=cid,source_frame=fid,source_step=job['step'],
                       observed_bbox=box.tolist(),mid=s['mid'],indicators=points)
        return True

    def _revisit_end(self,obs,r,reason):
        self._route_log(obs,'revisit_done',cid=r['cid'],source_frame=r['fid'],moves=r['moves'],reason=reason)
        self._revisit_jobs.pop(r['cid'],None)

    def _revisit_inputs(self,obs,r):
        node=SimpleNamespace(observation_ids=(),reported=False)
        packet,why=sensor_bridge.project_native(self,obs,node)
        if packet is None or packet['frame_id']!=packet['source_frame_id']:
            packet,why=sensor_bridge.project_current_after_capture(self,obs,node)
        if packet is None or packet['frame_id']!=packet['source_frame_id']:return None,why
        cells=camera_patch(self,packet)
        if cells is None:return None,'clearance_map_missing'
        sf=self._surface.get(r['cid'],{})
        if sf.get('raw_hash')!=r['digest'] or sf.get('fid')!=r['fid'] or sf.get('mid')!=r['mid']:
            return None,'source_binding_changed'
        hdr,raw=self.client.get_frame_image(r['fid'])
        if not hdr.get('found') or not raw or hashlib.sha256(raw).hexdigest()!=r['digest']:return None,'source_rgb_changed'
        rgb=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape[:2]!=(518,518):return None,'source_grid_unavailable'
        rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        source=_geometry._frame_geometry(self,r['fid'],sf)
        live_fid=packet['frame_id']
        head,live=self.client.get_frame_image(live_fid)
        if not head.get('found') or not live:return None,'live_frame_missing'
        live_bgr=cv2.imdecode(np.frombuffer(live,np.uint8),cv2.IMREAD_COLOR)
        if live_bgr is None or not same_live_rgb(cv2.cvtColor(live_bgr,cv2.COLOR_BGR2RGB),vggt_rgb(obs.rgb)):
            return None,'live_rgb_not_bound'
        current=_geometry._frame_geometry(self,live_fid,dict(raw_hash=hashlib.sha256(live).hexdigest()))
        if source is None or current is None or self._surface_identity_snapshot['revision']!=packet['map_revision']:
            return None,'unaligned_source_or_live_geometry'
        stride=_geometry.STRIDE
        interior=_geometry._interior(sf['mask'],2)[::stride,::stride]
        pts=source['grid'][interior]
        valid=np.isfinite(pts).all(axis=1)
        if valid.sum()<15 or valid.mean()<.4:return None,'insufficient_mask_depth'
        # Select a real sample nearest the median, so the anchor lies on reconstructed mask support.
        good=pts[valid];median=np.median(good,axis=0)
        point=good[np.argmin(np.linalg.norm(good-median,axis=1))]
        scale=packet['scale'];src_pose=source['c2w'];cur_pose=current['c2w']
        src=((point-src_pose[:3,3])@src_pose[:3,:3])*scale*[1,-1,1]
        disp=self.align_R@(point-cur_pose[:3,3])*scale
        yaw=packet['map_pose'][2]
        anchor=[math.sin(yaw)*disp[0]-math.cos(yaw)*disp[1],disp[2],math.cos(yaw)*disp[0]+math.sin(yaw)*disp[1]]
        heading=self.align_R@cur_pose[:3,2];source_heading=self.align_R@src_pose[:3,2]
        l,t,x,y=np.clip(r['bbox'],0,518).astype(int)
        crop=rgb[t:y,l:x]
        if not crop.size or src[2]<=.05:return None,'invalid_source_box_depth'
        ref=dict(native_anchors=[anchor],anchors=[[anchor[0],anchor[1]+.19,anchor[2]]],
            boxes=[[(l+x)/1036,(t+y)/1036,(x-l)/518,(y-t)/518,src[2]]],crops=[crop],source_rgb=rgb,
            source_anchors=[src],source_yaws=[math.atan2(source_heading[1],source_heading[0])],
            focal_xy=np.diag(current['K'])[:2]/518.,source_focal_xy=np.diag(source['K'])[:2]/518.,
            camera_pitch=math.atan2(heading[2],np.linalg.norm(heading[:2])))
        return (dict(packet,cells=cells),ref),'ok'

    def _revisit_capture(self,obs,r):
        fid=(self._last_feed_info or {}).get('frame_id') if (self._last_feed_info or {}).get('is_keyframe') else None
        if fid is None:fid=self._tool_capture_frame().get('frame_id')
        if fid is None or fid==r['fid'] or fid in self._revisit_new_frames:return False
        head,raw=self.client.get_frame_image(fid)
        if not head.get('found') or not raw or hashlib.sha256(raw).hexdigest()==r['digest']:return False
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if img is None or not same_live_rgb(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),vggt_rgb(obs.rgb)):return False
        step=int(obs.step_count)
        existing=self._cue_frames.get(fid)
        if existing is None:
            self._cue_frames[fid]=dict(fid=fid,step=step,live=vggt_rgb(obs.rgb),goal=obs.goal_text,phase='select',
                due=step,retries=0,ids=[],cids=[],polled=False)
        elif existing['step']!=step or existing['goal']!=obs.goal_text:return False
        self._revisit_new_frames.add(fid)
        r.update(phase='review',new_frame=fid,new_hash=hashlib.sha256(raw).hexdigest(),capture_step=step)
        # The ordinary cue queue may already have processed the current frame earlier in this same act().
        for key,row in getattr(self,'_bound_answers',{}).items():
            if key[:3]==(str(obs.episode_id),obs.goal_text,fid) and key[4]==r['new_hash']:
                cid=row.get('candidate_id')
                if cid and row.get('verdict') in ('ACCEPT','REJECT','UNCERTAIN'):r['reviews'][cid]=row['verdict']
        self._route_log(obs,'revisit_captured',cid=r['cid'],source_frame=r['fid'],new_frame=fid,moves=r['moves'])
        return True

    def _revisit_action(self,obs):
        self._revisit_init(obs)
        step=int(obs.step_count)
        for r in list(self._revisit_jobs.values()):
            if r['phase']=='route' and step-r['step']>self.revisit_start_window:self._revisit_end(obs,r,'route_expired')
        r=next((v for v in self._revisit_jobs.values() if v['phase']=='route'),None)
        if r is None or self._revisit_step==step:return None
        self._revisit_step=step
        try:
            prepared,why=self._revisit_inputs(obs,r)
            if prepared is None:
                if r['last_reason']!=why:self._route_log(obs,'revisit_wait_geometry',cid=r['cid'],reason=why)
                r['last_reason']=why;return None
            packet,ref=prepared
            epoch=packet['map_revision']['num_loop_closures']
            remaining=min(self.revisit_max_moves-r['moves'],int(obs.max_steps)-step-1)
            prefix=None
            if r['progress'] is not None:
                prefix=r['progress'].resume(step,obs.previous_action,self._last_motion_failed,
                    packet['map_pose'],packet['scale'],epoch,max(remaining,0))
                if prefix==():
                    if not self._revisit_capture(obs,r):r['progress']=None
                    return None
                if prefix is None:r['progress']=None
            if remaining<=0:
                self._revisit_end(obs,r,'movement_budget');return None
            if not hasattr(self,'_revisit_channel'):self._revisit_channel=InstanceViewChannel()
            reply=self._revisit_channel.infer_pair(packet,ref,dict(step=step,remaining=remaining,resume=prefix))
            actions=reply.get('actions') or []
            pred=(reply.get('forecast') or [{}])[0]
            if (not actions or len(actions)>remaining or any(a not in (1,2,3) for a in actions) or
                    pred.get('mode')!='jepa_location' or not pred.get('visible') or not pred.get('box')):
                self._route_log(obs,'revisit_no_feasible_forecast',cid=r['cid'],reason=reply.get('reason'))
                return None
            r['progress']=InspectionProgress.issued(str(obs.episode_id),0,epoch,step,packet['map_pose'],
                packet['scale'],actions[0],actions[1:])
            r['moves']+=1
            self._route_log(obs,'revisit_jepa_motion',cid=r['cid'],source_frame=r['fid'],actions=actions,
                            predicted_box=pred['box'],num_plans=reply.get('candidates'),resumed=prefix is not None)
            return int(actions[0])
        except ERRORS as exc:
            self._route_log(obs,'revisit_inputs_unavailable',cid=r['cid'],reason=type(exc).__name__);return None

    def _explore_action(self,obs):
        if self.target_instance_id is None and not getattr(self,'_cue_ready_instances',()) and not self._explore_recovery_stage:
            act=self._revisit_action(obs)
            if act is not None:
                if self._explore_follower is not None:self._explore_follower.dead_reckon(act)
                return act
        return super()._explore_action(obs)

    def _route_action(self,obs,slot):
        move=self._revisit_action(obs) if self.target_instance_id is None else None
        return move if move is not None else super()._route_action(obs,slot)

    def observe_revisit_review(self,obs,job,verdict):
        self._revisit_init(obs)
        for r in self._revisit_jobs.values():
            if r.get('new_frame')==job['fid'] and verdict in ('ACCEPT','UNCERTAIN','REJECT'):
                r['reviews'][job['cid']]=verdict

    def _process_queued_picks(self):
        super()._process_queued_picks()
        obs=self._last_observation
        if obs is None:return
        self._revisit_init(obs)
        for r in list(self._revisit_jobs.values()):
            if r['phase']!='review':continue
            for cid,verdict in list(r['reviews'].items()):
                entry=self._surface.get(cid,{})
                if entry.get('raw_hash')!=r['new_hash']:continue
                a=SimpleNamespace(candidate_id=r['cid'],frame_id=r['fid'])
                b=SimpleNamespace(candidate_id=cid,frame_id=r['new_frame'])
                try:relation=_geometry._pair(self,a,b)
                except ERRORS:relation='unknown'
                if r.setdefault('relations',{}).get(cid)!=(relation,verdict):
                    r['relations'][cid]=(relation,verdict)
                    self._route_log(obs,'revisit_strict_review',cid=r['cid'],new_cid=cid,new_frame=r['new_frame'],
                        relation=relation,verdict=verdict)
                if relation=='same' and verdict=='ACCEPT':
                    self._revisit_end(obs,r,'same_instance_strictly_accepted');break
            else:
                if int(obs.step_count)-r['capture_step']>=self.revisit_review_window:
                    self._revisit_end(obs,r,'fresh_evidence_window_ended')
