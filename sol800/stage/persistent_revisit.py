"""Return to an uncertain visual observation after it leaves the current view."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"uncertain_revisit_20261204"))
sys.path.insert(0,str(ROOT/"track_prompt_20261205"))
from revisit_route import _geometry, same_live_rgb, vggt_rgb
from review_hint import add_advisory


def rotate(delta, heading):
    return [math.sin(heading)*delta[0]-math.cos(heading)*delta[1],delta[2],
            math.cos(heading)*delta[0]+math.sin(heading)*delta[1]]


class PersistentRevisit:
    def _tool_commit_candidates(self, reviews, label=""):
        # Snapshot advice before the native semantic tool consumes it.
        candidates = [] if not isinstance(reviews,(list,tuple)) else [
            r["candidate_id"] for r in reviews if isinstance(r,dict) and r.get("candidate_id")
            and self._held.get(r["candidate_id"],{}).get("advice")=="ACCEPT"]
        result = super()._tool_commit_candidates(reviews,label)
        obs = self._last_observation
        if obs is not None:
            for cid in candidates:
                self._remember_revisit(obs,cid)
        return result

    def _hold_identity(self, oid, reason, relations):
        result = super()._hold_identity(oid, reason, relations)
        obs = self._last_observation
        record = self.instance_store.get_observation(oid)
        if obs is not None and record is not None and oid in self._dup_ledger:
            self._remember_revisit(obs, record.candidate_id, pending_identity=oid)
        return result

    def _memory(self, obs):
        key = (str(obs.episode_id),obs.goal_text)
        if getattr(self,"_retained_owner",None)!=key:
            self._retained_owner=key
            self._retained={}
            self._returning=None
        return self._retained

    def _remember_revisit(self,obs,cid,pending_identity=None):
        pool=self._memory(obs)
        row=self._proposal_queue.get(cid,{})
        required_status="uncertain" if pending_identity is None else "duplicate_review"
        if row.get("status")!=required_status or self._source_key(obs,cid) in self._source_rejections:
            return
        src=self._surface.get(cid,{})
        frame=src.get("fid")
        mask=src.get("mask")
        key=frame,cid
        if (frame is None or frame!=row.get("frame_id") or not isinstance(mask,np.ndarray)
                or mask.dtype!=bool or mask.shape!=(518,518) or not mask.any() or key in pool):
            return
        info,jpg=self.client.get_frame_image(frame)
        if not info.get("found") or sha256(jpg).hexdigest()!=src.get("raw_hash"):
            return
        transform=self.client.get_frame_pose(frame)
        pool[key]=dict(frame=frame,cid=cid,orig=bytes(jpg),mask=mask.copy(),step=int(obs.step_count),
                       status="waiting",attempts=0,identity=pending_identity)
        self._route_log(obs,"stored_uncertain_view",cid=cid,frame=frame,source_sha256=src["raw_hash"],
                        has_map_pose=transform is not None,native_status=required_status)

    def _retain_is_open(self,job):
        cid=job["cid"]
        status=self._proposal_queue.get(cid,{}).get("status")
        if job["identity"] is not None:
            return status=="duplicate_review" and job["identity"] in self._dup_ledger
        return status=="uncertain" and cid not in self.instance_store._candidate_to_observation

    def _view_geometry(self,obs,job):
        src=self._surface.get(job["cid"],{})
        geometry=_geometry._frame_geometry(self,job["frame"],src)
        if geometry is None:
            return None
        points=geometry["grid"][_geometry._interior(job["mask"],2)[::_geometry.STRIDE,::_geometry.STRIDE]]
        good=points[np.isfinite(points).all(1)]
        if len(good)<15:
            return None
        point=good[np.argmin(np.linalg.norm(good-np.median(good,axis=0),axis=1))]
        camera=geometry["c2w"]
        axial=((point-camera[:3,3])@camera[:3,:3])*[1,-1,1]
        if axial[2]<=0:
            return None
        y,x=np.nonzero(job["mask"])
        bounds=np.array([x.min(),y.min(),x.max()+1,y.max()+1])
        im=cv2.cvtColor(cv2.imdecode(np.frombuffer(job["orig"],np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        l,t,r,b=bounds
        return dict(point=point,camera=camera,intrinsics=geometry["K"],axial=axial,box=bounds/518.,
                    crop=im[t:b,l:r].copy())

    def _rank_positions(self, geom, scale, distinct_view):
        grid=self.grid
        follower=self.follower
        camera=np.asarray(geom["camera"])
        origin=self.align_R@camera[:3,3]
        world=self.align_R@geom["point"]
        direction=self.align_R@camera[:3,2]
        y0=math.atan2(direction[1],direction[0])
        ahead=np.array([math.cos(y0),math.sin(y0)])
        side=np.array([-ahead[1],ahead[0]])
        candidates=[]
        for offset in (np.zeros(2),.25*side,-.25*side,-.25*ahead,.25*ahead,.50*side,-.50*side):
            requested=origin[:2]+offset/scale
            cell=grid.world_to_cell(requested)
            if grid.nearest_traversable(cell,0)!=cell:
                continue
            path=grid.astar((follower.x,follower.y),requested,snap_radius=2)
            if path is None or len(path)==0:
                continue
            path=grid.shortcut(path)
            d=world-np.r_[requested,origin[2]]
            # Turn toward the observed point, retaining the source camera pitch.
            yaw=math.atan2(d[1],d[0])
            pitch=math.atan2(direction[2],np.linalg.norm(direction[:2]))
            x,y,z=rotate(d,yaw)
            projected=[x,math.cos(pitch)*y-math.sin(pitch)*z,math.sin(pitch)*y+math.cos(pitch)*z]
            meters=scale*sum(np.linalg.norm(np.asarray(a)-b) for a,b in zip(path,path[1:]))
            if meters > 2.75:
                continue
            candidates.append(dict(xy=requested.tolist(), yaw=yaw, relative_yaw=math.remainder(y0-yaw,math.tau),
                projected=(np.asarray(projected)*scale).tolist(), meters=float(meters),path=path,height=origin[2],
                view_offset=float(np.linalg.norm(offset))))
        if not candidates:
            return None, []
        with tempfile.TemporaryDirectory(prefix="native_revisit_",dir=HERE/"trial19") as folder:
            packet=Path(folder)/"view.npz"
            np.savez(packet,source=geom["axial"]*scale,box=geom["box"],crop=geom["crop"],
                     focal=np.diag(geom["intrinsics"])[:2]/518.,
                     views=[r["projected"] for r in candidates],yaw=[r["relative_yaw"] for r in candidates])
            output=subprocess.check_output([str(ROOT/"mapping_runtime/env/bin/python"),"-B",
                                            str(HERE/"view_rank.py"),str(packet)], text=True,timeout=95)
        reply=json.loads(next(line.split(" ",1)[1] for line in output.splitlines() if line.startswith("REVISIT_VIEWS ")))
        for row,score,box in zip(candidates,reply["scores"],reply["boxes"]):
            row.update(score=score,box=box)
        valid=[r for r in candidates if r["score"]>0]
        def value(r):
            novel=.16*r["view_offset"] if distinct_view else 0.
            return r["score"]+novel-.035*r["meters"]
        return max(valid,key=value,default=None), candidates

    def _begin_return(self,obs):
        memory=self._memory(obs)
        if self._adjusting or self._scanning or self._last_motion_failed or self._nav_recovery_queue:
            return False
        step=int(obs.step_count)
        for job in sorted(memory.values(),key=lambda r:-r["step"]):
            if job["status"]!="waiting" or step-job["step"]<3 or step-job["step"]>80:
                continue
            if not self._retain_is_open(job):
                job["status"]="superseded"
                continue
            if step-job.get("last_try",-100)<3 or job["attempts"]>=3:
                continue
            if not self._can_relook(obs,job):
                continue
            job["attempts"]+=1
            job["last_try"]=step
            locked=self._metric_scale_value()
            if locked is None or self.client.get_frame_pose(job["frame"]) is None:
                continue
            # Start the native return planner at the original observed camera before ranking
            # adjacent alternatives. Keep the previous task as a suspended controller.
            saved={k:getattr(self,k) for k in ("mode","target_point","target_candidate_id","target_instance_id",
                "follower","grid","_selected_evidence","_explore_follower","_active_frontier_key",
                "_last_plan_step","_metric_replan_required","_plan_failures")}
            self.follower=None
            output=self._schedule_revisit(job["frame"])
            if not output.get("navigating"):
                self.__dict__.update(saved)
                self._route_log(obs,"retained_return_wait",cid=job["cid"],reason=output.get("error"))
                continue
            revision=self.client.last_frame_snapshot_revision
            if getattr(self,"_surface_identity_snapshot",{}).get("revision")!=revision:
                self._surface_identity_snapshot={}
            geom=self._view_geometry(obs,job)
            if geom is None or self._surface_identity_snapshot.get("revision")!=revision:
                self.__dict__.update(saved)
                self._route_log(obs,"retained_return_wait",cid=job["cid"],reason="source_geometry_not_bound_to_plan")
                continue
            try:
                selected,options=self._rank_positions(geom,locked,job["identity"] is not None)
            except (subprocess.SubprocessError,StopIteration,ValueError) as exc:
                selected,options=None,[]
                self._route_log(obs,"retained_rank_unavailable",cid=job["cid"],reason=type(exc).__name__)
            if selected is None:
                self.__dict__.update(saved)
                continue
            self.target_point=self.align_R.T@np.r_[selected["xy"],selected["height"]]
            self.follower.set_path(selected["path"])
            job.update(status="returning",started=step,saved=saved,yaw=selected["yaw"],recent_actions=[])
            self._returning=job
            self._route_log(obs,"retained_jepa_view_selected",cid=job["cid"],frame=job["frame"],
                choices=[dict(meters=r["meters"],score=r["score"],box=r["box"]) for r in options],
                selected_score=selected["score"],route_m=selected["meters"],prior_target=saved["target_instance_id"])
            return True
        return False

    def _capture_return(self,obs,job):
        info=self._tool_capture_frame()
        frame=info.get("frame_id")
        if frame is None or frame==job["frame"]:
            return False
        hd,jpg=self.client.get_frame_image(frame)
        if not hd.get("found") or not jpg:
            return False
        decoded=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
        if decoded is None or not same_live_rgb(cv2.cvtColor(decoded,cv2.COLOR_BGR2RGB),vggt_rgb(obs.rgb)):
            return False
        step=int(obs.step_count)
        self._cue_frames.setdefault(frame,dict(fid=frame,step=step,live=vggt_rgb(obs.rgb),goal=obs.goal_text,
                                              phase="select",due=step,retries=0,ids=[],cids=[],polled=False))
        self._cue_frames[frame]["retained_return"] = dict(source=job["frame"],rgb_sha256=sha256(jpg).hexdigest())
        # Use only a projection from the real selected source and the just captured camera.
        self._surface_identity_snapshot={}
        geom=self._view_geometry(obs,job)
        current=_geometry._frame_geometry(self,frame,dict(raw_hash=sha256(jpg).hexdigest()))
        if geom is not None and current is not None:
            cur=current["c2w"]
            p=(geom["point"]-cur[:3,3])@cur[:3,:3]
            if p[2]>.05:
                pix=current["K"]@p; uv=pix[:2]/pix[2]
                if np.all((uv>=2)&(uv<516)):
                    self._cue_frames[frame]["retained_return"]["pixel"]=uv.tolist()
        self._route_log(obs,"retained_revisit_sent",cid=job["cid"],frame=frame,source_frame=job["frame"])
        return True

    def _nav_action(self,obs):
        self._memory(obs)
        if self._returning is None:
            self._begin_return(obs)
        job=self._returning
        if job is None:
            return super()._nav_action(obs)
        # The native decision client retains authority over other registered navigation targets.
        if self.target_instance_id is not None or self.target_candidate_id is not None:
            job["status"]="waiting"
            self._returning=None
            return super()._nav_action(obs)
        reach = self.reach_m
        self.reach_m = min(reach, .28)
        follower=self.follower
        old_reach=follower.reach_m if follower is not None else None
        if follower is not None:
            follower.reach_m=self.reach_m
        try:
            action,arrived,stuck=super()._nav_action(obs)
        finally:
            self.reach_m=reach
            if follower is not None:
                follower.reach_m=old_reach
        if arrived and self.follower is not None:
            diff=math.remainder(job["yaw"]-self.follower.yaw,math.tau)
            if abs(diff)>math.radians(18):
                action=2 if diff>0 else 3
                arrived=False
        recent=job["recent_actions"]
        stalled_turn=action in (2,3) and recent[-3:]==[3 if action==2 else 2,action,3 if action==2 else 2]
        if action in (1,2,3) and not stuck and not stalled_turn and int(obs.step_count)-job["started"]<13 and self._relook_motion(obs,job,action):
            self._route_log(obs,"retained_return_action",cid=job["cid"],requested=action)
            self._retained_offered=(int(obs.step_count),job["cid"],action)
            return action,False,False
        captured=arrived and self._capture_return(obs,job)
        if stalled_turn:
            self._route_log(obs,"retained_return_wait",cid=job["cid"],reason="opposite_turns_without_forward")
        saved=job.pop("saved")
        job["status"]="sent" if captured else "waiting"
        self._returning=None
        self.__dict__.update(saved)
        if self.target_point is not None:
            self._metric_replan_required=True
            if self._plan_to_target(obs):
                return super()._nav_action(obs)
        return None,False,False

    def _record_and_update(self,obs,action):
        super()._record_and_update(obs,action)
        offered=getattr(self,"_retained_offered",None)
        self._retained_offered=None
        if offered and offered[0]==int(obs.step_count):
            if self._returning is not None and self._returning["cid"]==offered[1]:
                self._returning["recent_actions"].append(int(action))
            self._route_log(obs,"retained_return_received",cid=offered[1],requested=offered[2],
                            actual=int(action),matches=int(action)==offered[2])

    def _autonomous_explore_action(self,obs):
        self._memory(obs)
        if self._returning is None and self._begin_return(obs):
            action,_,_=self._nav_action(obs)
            if action is not None:
                return action
        if self._returning is None and hasattr(self, '_continue_exploration_branch'):
            action = self._continue_exploration_branch(obs)
            if action is not None:
                return action
        return super()._autonomous_explore_action(obs)

    def _chat(self,obs,job,kind,prompt,images):
        info=job.get("retained_return")
        if kind=="native_cue_select" and info and info.get("pixel"):
            rgb=dict(images).get("source_frame")
            if rgb and sha256(rgb).hexdigest()==info["rgb_sha256"]:
                prompt=add_advisory(prompt,info["pixel"],[])
        return super()._chat(obs,job,kind,prompt,images)
