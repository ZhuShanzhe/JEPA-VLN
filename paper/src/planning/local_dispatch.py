"""Reversible admission of speculative review work. No target or pose is deleted."""
import math
import numpy as np
from evidence_rooms import cut_plane
from metric_instance_geometry import camera_coordinates,transform_point,target_ray,camera_matrix

def defer_reason(*,age,origin,here,edges,old_room,new_room,relocated,protected,visible,weak):
    if protected or visible or age<=6 or origin is None or here is None:return None
    distance=float(np.linalg.norm(here-origin))
    if not math.isfinite(distance) or distance<=.85:return None
    across=any(cut_plane(e,origin,here) for e in edges)
    different=old_room is not None and new_room is not None and old_room!=new_room
    if (across or different) and distance>1.05:return 'other_side'
    if relocated and distance>1.75:return 'earlier_exploration_area'
    if weak and age>=20 and distance>2.50:return 'remote_low_confidence'
    return None

class LocalDispatch:
    def _xm_scope_reset(self,obs):
        tag=(obs.episode_id,str(obs.goal_text),id(self._low_map))
        if tag==getattr(self,'_scope_key',None):return
        self._scope_key=tag;self._scope_park={}
        self._scope_shift=-1

    def _observe_low_obstacles(self,obs):
        super()._observe_low_obstacles(obs)
        self._xm_scope_reset(obs)
        if self._low_pose is None:return
        leg=self._xm.leg
        if leg and int(leg['started'])>self._scope_shift:
            if np.linalg.norm(np.asarray(self._low_pose[:2])-leg['origin'])>=2.25:
                self._scope_shift=int(leg['started'])
                self._route_log(obs,'review_scope_shift',before=self._scope_shift)

    def _xm_time(self,j):
        fid=j.get('frame',j.get('fid'))
        stamp=self._geometry_frame_steps.get(fid)
        if stamp is None:stamp=getattr(self,'_cue_frames',{}).get(fid,{}).get('step')
        if stamp is None:stamp=j.get('source_step',j.get('step'))
        return stamp

    def _xm_visible(self,j,source,now):
        # Only allow a possible match to trigger normal re-observation, never confer identity.
        if j.get('xy') is None:return False
        frame=self._metric_instance_camera.frames.get(source)
        a=self._er_poses.get(source);b=self._er_poses.get(now)
        if frame is None or a is None or b is None or self._obstacle_depth is None:return False
        mask=j.get('mask')
        if not isinstance(mask,np.ndarray) or mask.shape!=frame.bundle.rgb.shape[:2]:mask=None
        point=target_ray(frame.bundle,j.get('xy'),mask=mask)
        if point is None:return False
        at=camera_coordinates(b,transform_point(a,point))
        if not np.isfinite(at).all() or at[2]<=.1:return False
        # A smaller view of the same old patch should not interrupt an exit.
        # A new perceptual proposal from this camera is always eligible separately.
        if np.linalg.norm(at)>max(1.6,1.15*np.linalg.norm(point)):return False
        uv=(camera_matrix(self._room_camera_hfov)@at)[:2]/(518.*at[2])
        depth=np.asarray(self._obstacle_depth).squeeze()
        if depth.ndim!=2 or np.any(uv<=0) or np.any(uv>=1):return False
        x,y=np.floor(uv*depth.shape[::-1]).astype(int)
        patch=depth[max(0,y-2):y+3,max(0,x-2):x+3]
        return bool(np.count_nonzero(np.abs(patch-at[2])<.08+.04*at[2])>=3)

    def _xm_defer(self,obs,j):
        now=int(obs.step_count); ts=self._xm_time(j)
        if ts is None or self._low_pose is None or now-ts<=6:return None
        pose=self._er_poses.get(ts)
        if pose is None:return None
        if j.get('identity') is not None or j.get('active_reacquire') or self._linked_instance(j) is not None:return None
        if j.get('geometry_retry') and j.get('source_ref') and now-j.get('step',ts)<=10:return None
        origin=np.array([pose[0,3],-pose[2,3]])
        q=np.asarray(self._low_pose[:2])
        why=defer_reason(age=now-ts,origin=origin,here=q,edges=self._er_edges,
            old_room=self._er_owner.get(ts),new_room=self._er_room,relocated=ts<self._scope_shift,
            protected=False,visible=False,weak=j.get('reason') in ('occluded','unclear','cropped'))
        if why is not None and self._xm_visible(j,ts,now):return None
        return why

    def _select_relook(self,obs,jobs):
        self._xm_scope_reset(obs)
        if self._active_review is not None or self._registered_leg() or self._approach or getattr(self,'_acquire_lease',None):
            return super()._select_relook(obs,jobs)
        # No mutation of shared group budgets, asynchronous proposals, reported masks
        # or source records. Re-evaluate distance, new views and geometry every dispatch.
        eligible=[]
        for job in jobs:
            stamp=self._xm_time(job)
            fid=job.get('frame',job.get('fid'))
            k=(stamp,fid,job.get('cid'),job.get('mask_id',job.get('mid')),job.get('raw_hash') or job.get('digest'))
            cause=self._xm_defer(obs,job)
            if cause:
                if k not in self._scope_park:
                    self._route_log(obs,'review_scope_park',source_step=stamp,frame=fid,reason=cause)
                self._scope_park[k]=int(obs.step_count)
                continue
            if k in self._scope_park:
                self._scope_park.pop(k)
                self._route_log(obs,'review_scope_eligible',source_step=stamp,frame=fid)
            eligible.append(job)
        self._scope_park={k:t for k,t in self._scope_park.items() if obs.step_count-t<=30}
        return super()._select_relook(obs,eligible)

    def _xm_free_leg(self):
        # A new metric route owns exploration. The old SLAM follower endpoint
        # is not a valid local resume pointer. Keep the global opening rays.
        super()._xm_free_leg()
        if not self._registered_leg() and not self._active_review and not self._approach:
            self._selected_branch=None
            self._paused_branch=None

def install_local_dispatch(agent):
    if not isinstance(agent,LocalDispatch):
        agent.__class__=type('ScopedReviewAgent',(LocalDispatch,type(agent)),{})
