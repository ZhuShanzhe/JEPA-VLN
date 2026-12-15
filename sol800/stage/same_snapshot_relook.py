"""Plan a new observation pose from a single consistent map snapshot."""
from hashlib import sha256
import math
import subprocess

import cv2
import numpy as np

from unselected_relook import MAX_RELOOK_ACTIONS, SUSPENDED_ROUTE


STRIDE = 6
SUSPEND = (
    "mode", "target_point", "target_candidate_id", "target_instance_id", "follower",
    "grid", "_selected_evidence", "_explore_follower", "_active_frontier_key",
    "_last_plan_step", "_metric_replan_required", "_plan_failures",
    *SUSPENDED_ROUTE,
)


def snapshot_source(frame, job):
    from sensor_bridge import GRID_SIZE, rgb_aligned, skew_view

    original = job["orig"]
    if sha256(original).hexdigest()!=job["raw_hash"]:
        return None
    bgr = cv2.imdecode(np.frombuffer(original,np.uint8),cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape[0]!=bgr.shape[1]:
        return None
    rgb=cv2.cvtColor(cv2.resize(bgr,(GRID_SIZE,GRID_SIZE),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    if not rgb_aligned(frame,rgb,STRIDE):
        return None
    view=skew_view(frame,1.,STRIDE)
    count=(GRID_SIZE+STRIDE-1)//STRIDE
    return view if view is not None and view["grid"].shape[:2]==(count,count) else None


class SameSnapshotRelook:
    def _process_queued_picks(self):
        value=super()._process_queued_picks()
        # The specialised queue must never enter the inherited return-to-source scheduler.
        obs=self._last_observation
        if obs is not None:
            memory=self._memory(obs)
            for key,job in list(memory.items()):
                if job.get("unselected"):
                    memory.pop(key)
        return value

    def _read_relook_snapshot(self):
        frames=self.client.get_frame_points(stride=STRIDE)
        revision=self.client.last_frame_snapshot_revision
        if not isinstance(revision,dict):
            return None
        by_id={int(f["frame_id"]):f for f in frames if f.get("pose") is not None}
        if len(by_id)<5:
            return None
        return frames,by_id,dict(revision)

    def _frozen_source_geometry(self,obs,job,frame,revision):
        view=snapshot_source(frame,job)
        if view is None:
            return None
        old=getattr(self,"_surface_identity_snapshot",{})
        fid=job["frame"]
        # The inherited exact-mask geometry reader must not fetch a second snapshot.
        self._surface_identity_snapshot=dict(token=(str(obs.episode_id),int(obs.step_count)),
            frames={fid:frame},views={fid:(job["raw_hash"],view)},revision=revision)
        try:
            return super()._view_geometry(obs,job)
        finally:
            self._surface_identity_snapshot=old

    def _same_snapshot_plan(self,obs,job,snapshot):
        from agents import navigator as nav

        frames,by_id,revision=snapshot
        fid=job["frame"]
        source=by_id.get(fid)
        if source is None:
            return "source_frame_not_in_snapshot"
        ordered=sorted(by_id)
        poses=np.stack([by_id[i]["pose"] for i in ordered]).astype(np.float64)
        if self.align_R is None:
            self.align_R=nav.gravity_alignment(poses,cam_up=nav.mount_compensated_cam_up())
        geom=self._frozen_source_geometry(obs,job,source,revision)
        if geom is None:
            return "source_rgb_or_mask_depth_unavailable"
        grid,scale=self._build_metric_grid(frames,self.align_R)
        if grid is None or scale is None:
            return "metric_grid_unavailable"
        if self._metric_scale_value() is None:
            return "metric_anchor_not_calibrated"
        self.grid=grid
        self.follower=nav.PathFollower(scale=scale,reach_m=.26)
        self._refresh_anchor(poses,np.asarray(ordered))
        if self.follower.anchor_frame!=ordered[-1]:
            return "current_pose_not_bound_to_snapshot"
        origin=(self.follower.x,self.follower.y)
        self._apply_nav_temporary_blocks(obs)
        selected,options=self._rank_positions(geom,scale,True)
        if selected is None:
            return "no_reachable_ranked_view" if options else "no_reachable_view_cells"
        # Position, heading, reprojected cue and the complete A* footpath belong to this snapshot.
        self.target_point=self.align_R.T@np.r_[selected["xy"],selected["height"]]
        self.follower.set_path(selected["path"])
        self._last_plan_step=int(obs.step_count)
        job.update(yaw=selected["yaw"],tilt=selected["tilt"],revision=revision,
                   scale=float(scale),current_xy=list(origin))
        self._route_log(obs,"same_snapshot_jepa_view",source_frame=fid,anchor_frame=ordered[-1],
                        revision=revision,route_m=round(selected["meters"],3),
                        offset_m=round(selected["view_offset"],3),
                        ranking_score=selected["score"],candidates=len(options),tilt=selected["tilt"])
        return None

    def _begin_return(self,obs):
        if self._returning is not None:
            return False
        if self._adjusting or self._scanning or self._last_motion_failed or self._nav_recovery_queue:
            return False
        steps=int(obs.step_count)
        hints=self._hint_pool()
        due=[job for job in hints.values() if job["status"]=="waiting"
             and steps-job["step"]<=38 and steps-job.get("direct_try",-100)>=4]
        if not due or steps-getattr(self,"_direct_snapshot_step",-100)<3:
            return super()._begin_return(obs)
        self._direct_snapshot_step=steps
        snapshot=self._read_relook_snapshot()
        if snapshot is None:
            self._route_log(obs,"same_snapshot_wait",reason="no_consistent_map")
            return super()._begin_return(obs)
        saved={k:getattr(self,k) for k in SUSPEND}
        for job in sorted(due,key=lambda value:-value["step"])[:3]:
            if not self._can_relook(obs,job):
                continue
            job["direct_try"]=steps
            try:
                reason=self._same_snapshot_plan(obs,job,snapshot)
            except (OSError,RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as error:
                reason=f"planning_{type(error).__name__}: {str(error)[:150]}"
            if reason is not None:
                self.__dict__.update(saved)
                self._route_log(obs,"same_snapshot_wait",source_frame=job["frame"],reason=reason,
                                revision=snapshot[2])
                continue
            self.target_candidate_id=None
            self.target_instance_id=None
            self._selected_evidence=None
            self._metric_replan_required=False
            self.mode="nav"
            job.update(status="returning",started=steps,saved=saved,recent_actions=[],snapshot_direct=True)
            self._returning=job
            self._hint_returns+=1
            return True
        return super()._begin_return(obs)

    def _resume_after_snapshot(self,obs,job,captured,reason):
        saved=job.pop("saved")
        job["status"]="sent" if captured else "failed"
        self._returning=None
        self.__dict__.update(saved)
        self._route_log(obs,"same_snapshot_relook_done",source_frame=job["frame"],
                        fresh_view=bool(captured),reason=reason)
        if self.target_point is not None:
            self._metric_replan_required=True
            if self._plan_to_target(obs):
                from agents.nav_agent import NavAgent
                return NavAgent._nav_action(self,obs)
        return None,False,False

    def _nav_action(self,obs):
        self._memory(obs)
        if self._returning is None and any(j["status"]=="waiting" for j in self._hint_pool().values()):
            self._begin_return(obs)
        job=self._returning
        if job is None or not job.get("snapshot_direct"):
            return super()._nav_action(obs)
        step=int(obs.step_count)
        if not self._can_relook(obs,job,continuing=True):
            return self._resume_after_snapshot(obs,job,False,"shared_cue_budget")
        if step-job["started"]>=MAX_RELOOK_ACTIONS:
            return self._resume_after_snapshot(obs,job,False,"view_budget")
        if self._last_motion_failed:
            return self._resume_after_snapshot(obs,job,False,"motion_blocked")
        online=self.client.get_state()
        if int(online.get("num_loop_closures",job["revision"]["num_loop_closures"]))!=job["revision"]["num_loop_closures"]:
            snapshot=self._read_relook_snapshot()
            if snapshot is None:
                return self._resume_after_snapshot(obs,job,False,"cannot_rebind_after_loop_closure")
            reason=self._same_snapshot_plan(obs,job,snapshot)
            if reason is not None:
                return self._resume_after_snapshot(obs,job,False,reason)
        action,arrived=self.follower.next_action()
        gate=getattr(self,"_sightline_action",None)
        guarded=gate(obs,job,action,arrived) if gate is not None else None
        if guarded is not None:
            if self._returning is job and guarded[0] is not None and not self._relook_motion(obs,job,guarded[0]):
                return self._resume_after_snapshot(obs,job,False,"shared_cue_budget")
            return guarded
        if arrived:
            error=math.remainder(job["yaw"]-self.follower.yaw,math.tau)
            pitch=self._early_mount_pitch+30*(self.calibrator.actions.count(4)-self.calibrator.actions.count(5))
            if abs(error)>math.radians(18):
                action=2 if error>0 else 3
            elif abs(job["tilt"]-pitch)>16:
                action=4 if job["tilt"]>pitch else 5
            else:
                result=self._capture_return(obs,job)
                return self._resume_after_snapshot(obs,job,result,"view_sent" if result else "capture_unavailable")
        if action not in (1,2,3,4,5):
            return self._resume_after_snapshot(obs,job,False,"no_followable_action")
        if not self._relook_motion(obs,job,int(action)):
            return self._resume_after_snapshot(obs,job,False,"shared_cue_budget")
        self._retained_offered=(step,job["cid"],int(action))
        self._route_log(obs,"same_snapshot_relook_action",source_frame=job["frame"],action=int(action))
        return int(action),False,False


def install_same_snapshot(agent):
    agent.__class__=type("SameSnapshotRelookAgent",(SameSnapshotRelook,type(agent)),{})
