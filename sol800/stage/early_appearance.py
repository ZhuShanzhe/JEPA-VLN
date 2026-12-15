"""Review exact RGB/SAM proposals before the asynchronous map is ready."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

STAGE = Path(__file__).resolve().parent
OUT = STAGE/"trial19"
TURNS = {2:(1,0),3:(-1,0),4:(0,1),5:(0,-1)}
MAX_HOLD_MOVES = 4


class EarlyAppearance:
    def _early_memory(self):
        if getattr(self,"_early_episode",None) is not self._proposal_queue:
            self._early_episode=self._proposal_queue
            self._early_views={}
            self._early_applied=None
            self._early_return=None
            self._early_resume_after=-1
        return self._early_views

    def _chat(self,obs,job,kind,prompt,images):
        if kind=="native_cue_select":
            parts=dict(images)
            overlay=parts.get(f'som_{job["fid"]}')
            if overlay:
                job["selected_overlay_hash"]=sha256(overlay).hexdigest()
            uv=job.get("early_projection")
            if uv is not None:
                x,y=[round(100*v) for v in uv]
                prompt=(f"A previously selected surface may now be near ({x}% from left, {y}% from top) "
                        "after an in-place camera rotation. It is only a direction hint. Review the "
                        "actual original image and native SAM masks, and reject an unsupported match.\n\n"+prompt)
        return super()._chat(obs,job,kind,prompt,images)

    def _review_source(self,obs,job):
        super()._review_source(obs,job)
        if job.get("phase")!="pick" or not job.get("rgb") or not job.get("selected_overlay_hash"):
            return
        fid=job["fid"]
        meta,overlay=self.client.som_segment(fid)
        if (meta.get("frame_id")!=fid or not meta.get("pending_mapping") or not overlay
                or sha256(overlay).hexdigest()!=job["selected_overlay_hash"]):
            return
        rows={r["mask_id"]:r for r in meta["masks"]}
        goal_images=dict(self._goal_images_payload())
        source=job["rgb"]
        rgb=cv2.imdecode(np.frombuffer(source,np.uint8),cv2.IMREAD_COLOR)
        if rgb is None:
            return
        memory=self._early_memory()
        for index,ids in job["groups"]:
            for mid in ids:
                if (fid,mid) in memory or mid not in rows:
                    continue
                box=np.array(rows[mid]["bbox"],dtype=float)/1000
                shape=np.array(rgb.shape[1::-1])
                l,t=np.floor(box[:2]*shape).astype(int)
                r,b=np.ceil(box[2:]*shape).astype(int)
                if r-l<2 or b-t<2:
                    continue
                crop=rgb[t:b,l:r]
                ok,encoded=cv2.imencode('.jpg',crop,[cv2.IMWRITE_JPEG_QUALITY,95])
                if not ok:
                    continue
                target=f'goal_image_{index}'
                goals=[(target,goal_images[target])] if index is not None and target in goal_images else []
                if index is not None and not goals:
                    continue
                prompt=(f'Task: {job["goal"]}. Inspect exactly native SAM region {mid} in frame {fid}. '
                        'The first and third images retain original RGB. The numbered second image only identifies '
                        'the selected segment. Decide whether the selected surface itself plausibly belongs to the '
                        'requested object. Exclude shadows, glare, reflections and support surfaces without a '
                        'visible object boundary or distinctive physical part inside the selected segment. The crop '
                        'may include surrounding pixels. This is appearance triage only and cannot authorize a report. '
                        'Return JSON {"verdict":"ACCEPT|REJECT|UNCERTAIN","visual_cue":"diagnostic physical part","reason":"brief"}.')
                answer=self._chat(obs,job,"pre_geometry_appearance",prompt,
                                  [("source_frame",source),(f"som_{fid}",overlay),
                                   ("source_crop_original_rgb",encoded.tobytes()),*goals])
                answer=answer if isinstance(answer,dict) else {}
                vote=answer.get("verdict")
                credible=vote=="ACCEPT" and bool(str(answer.get("visual_cue") or "").strip())
                digest=sha256(source).hexdigest()
                self._note(obs,"early_appearance_review",job,mask_id=mid,verdict=vote,credible=credible,
                           source_sha256=digest,overlay_sha256=job["selected_overlay_hash"],
                           reason=str(answer.get("reason") or "")[:300])
                if credible and "early_projection" not in job:
                    actions=self.calibrator.actions
                    pitch=self._early_mount_pitch+30*(actions.count(4)-actions.count(5))
                    sensor_position=getattr(obs,"gps",None)
                    memory[(fid,mid)]=dict(fid=fid,mid=mid,step=int(obs.step_count),source=source,
                        digest=digest,box=box.tolist(),crop=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),turns=[],
                        status="waiting",return_attempts=0,source_pitch=pitch,
                        source_gps=np.asarray(sensor_position).tolist() if sensor_position is not None else None)

    def _submit_pick(self,obs,job):
        super()._submit_pick(obs,job)
        for key,record in self._early_memory().items():
            if key[0]!=job["fid"]:
                continue
            cid=self._cue_known.get(key)
            row=self._proposal_queue.get(cid,{})
            if row.get("frame_id")==key[0] and record["status"]!="registered":
                record.update(status="registered",cid=cid)
                self._note(obs,"early_geometry_ready",job,mask_id=key[1],cid=cid,
                           delay=int(obs.step_count)-record["step"])

    def _tool_pick_segment(self,frame_id,mask_ids,query="",goal_index=None):
        result=super()._tool_pick_segment(frame_id,mask_ids,query,goal_index)
        error=result.get("error")
        if not isinstance(error,dict) or error.get("code")!="SOM_CACHE_MISS":
            return result
        frame=self._cue_frames.get(int(frame_id),{})
        source=frame.get("rgb")
        selected_overlay=frame.get("selected_overlay_hash")
        if not source or not selected_overlay:
            return result
        hdr,current=self.client.get_frame_image(frame_id)
        if not hdr.get("found") or current!=source:
            return result
        hdr,overlay=self.client.som_segment(frame_id)
        if hdr.get("frame_id")!=int(frame_id) or not overlay:
            return result
        if sha256(overlay).hexdigest()!=selected_overlay:
            self._note(self._last_observation,"early_sam_cache_changed",frame)
            return result
        options={r["mask_id"] for r in hdr.get("masks",[])}
        if not set(mask_ids)<=options:
            return result
        self._note(self._last_observation,"early_sam_cache_restored",frame,selected_ids=list(mask_ids))
        return super()._tool_pick_segment(frame_id,mask_ids,query,goal_index)

    def _view_rank_without_depth(self,job):
        # With pure camera rotation, all points on a ray have the same reprojection.
        # The frozen view head gets unit optical rays, never invented metric depth.
        with tempfile.TemporaryDirectory(prefix="early_jepa_",dir=OUT) as folder:
            packet=Path(folder)/"view.npz"
            np.savez(packet,crop=job["crop"],box=job["box"],turns=job["turns"],focal=job["focal"],
                     source_pitch=job["source_pitch"])
            output=subprocess.check_output([str(STAGE.parent/"mapping_runtime/env/bin/python"),
                "-B",str(STAGE/"early_view_rank.py"),str(packet)],text=True,timeout=100)
        return json.loads(next(l[8:] for l in output.splitlines() if l.startswith("INPLACE ")))

    def _focal(self):
        # The RGB sensor is square in this evaluation. Use the frozen simulator intrinsics,
        # which are observation geometry and contain no ground-truth objects.
        return self._early_focal

    def _early_motion(self,obs):
        step=int(obs.step_count)
        memory=self._early_memory()
        for job in memory.values():
            if job["status"]=="waiting" and (step-job["step"]>=MAX_HOLD_MOVES or
                    step-job["step"]!=len(job["turns"]) or step<self._early_resume_after):
                job["status"]="remembered"
                if job["turns"]:
                    self._early_resume_after=max(self._early_resume_after,step+3)
                self._route_log(obs,"early_retained_for_return",frame=job["fid"],mask_id=job["mid"],
                                original_rgb_sha256=job["digest"],applied_turns=job["turns"])
        if self._last_motion_failed or self._nav_recovery_queue:
            return None
        for job in reversed(list(memory.values())):
            if job["status"]!="waiting" or len(job["turns"])!=step-job["step"]:
                continue
            if not self._can_relook(obs,job):
                continue
            job["focal"]=self._focal()
            try:
                result=self._view_rank_without_depth(job)
            except (subprocess.SubprocessError,StopIteration,ValueError) as exc:
                self._route_log(obs,"early_view_unavailable",frame=job["fid"],reason=type(exc).__name__)
                job["status"]="remembered"
                continue
            action=result.get("action")
            if action not in TURNS:
                job["status"]="remembered"
                self._early_resume_after=max(self._early_resume_after,step+3)
                self._route_log(obs,"early_retained_for_return",frame=job["fid"],mask_id=job["mid"],
                                original_rgb_sha256=job["digest"],applied_turns=job["turns"])
                continue
            if not self._relook_motion(obs,job,action):
                continue
            self._early_applied=dict(step=step,job=job,action=action,pixel=result.get("pixel"))
            self._route_log(obs,"early_jepa_inplace_planned",frame=job["fid"],mask_id=job["mid"],
                            action=action,candidates=result.get("options"))
            return action
        return None

    def _start_early_return(self,obs):
        step=int(obs.step_count)
        memory=self._early_memory()
        if (self._early_return is not None or getattr(self,"_returning",None) is not None
                or self.target_instance_id is not None or self.target_candidate_id is not None
                or self._adjusting or self._scanning or self._last_motion_failed or self._nav_recovery_queue):
            return
        for job in memory.values():
            if (job["status"]!="remembered" or not 6<=step-job["step"]<=45
                    or job["return_attempts"]>=2 or step-job.get("last_try",-100)<5):
                continue
            if not self._can_relook(obs,job):
                continue
            pose=self.client.get_frame_pose(job["fid"])
            if pose is None:
                continue
            job["return_attempts"]+=1
            job["last_try"]=step
            saved={k:getattr(self,k) for k in ("mode","target_point","target_candidate_id","target_instance_id",
                "follower","grid","_selected_evidence","_explore_follower","_active_frontier_key",
                "_last_plan_step","_metric_replan_required","_plan_failures")}
            queue=self._revisit_queue
            try:
                self._revisit_queue=job.setdefault("native_returns",{})
                self.follower=None
                plan=self._schedule_revisit(job["fid"])
            finally:
                self._revisit_queue=queue
            if not plan.get("navigating"):
                self.__dict__.update(saved)
                continue
            heading=self.align_R@pose[:3,2]
            self._early_return=dict(job=job,saved=saved,step=step,
                                   yaw=float(np.arctan2(heading[1],heading[0])))
            self._route_log(obs,"early_original_pose_return_started",frame=job["fid"],mask_id=job["mid"])
            return

    def _follow_early_return(self,obs):
        ret=self._early_return
        if ret is None:
            return None
        job=ret["job"]
        # Use the native path follower. Bypass only the competing learned return scheduler.
        from agents.nav_agent import NavAgent
        action,arrived,stuck=NavAgent._nav_action(self,obs)
        if arrived and self.follower is not None:
            delta=(ret["yaw"]-self.follower.yaw+np.pi)%(2*np.pi)-np.pi
            if abs(delta)>np.deg2rad(18):
                action=2 if delta>0 else 3
                arrived=False
        if not stuck and action in (1,2,3) and int(obs.step_count)-ret["step"]<10 and self._relook_motion(obs,job,action):
            return action,False,False
        if arrived:
            from frame_binding import vggt_rgb
            fid=self._tool_capture_frame().get("frame_id")
            if fid is not None and fid!=job["fid"]:
                step=int(obs.step_count)
                self._cue_frames.setdefault(fid,dict(fid=fid,step=step,live=vggt_rgb(obs.rgb),goal=obs.goal_text,
                                         phase="select",due=step,retries=0,ids=[],cids=[],polled=False))
                self._route_log(obs,"early_original_pose_return_frame",frame=fid,source_frame=job["fid"])
                if job["status"]=="remembered":
                    job["status"]="returned"
        self.__dict__.update(ret["saved"])
        self._early_return=None
        if self.target_point is not None:
            self._metric_replan_required=True
        return None

    def _process_queued_picks(self):
        obs=self._last_observation
        prior=getattr(self,"_early_new_view",None)
        if obs is not None and prior is not None and prior["step"]+1==int(obs.step_count):
            self._early_new_view=None
            self._init_cues()
            from frame_binding import vggt_rgb
            fid=self._tool_capture_frame().get("frame_id")
            if fid is not None and fid!=prior["fid"]:
                self._cue_frames.setdefault(fid,dict(fid=fid,step=int(obs.step_count),live=vggt_rgb(obs.rgb),
                   goal=obs.goal_text,phase="select",due=int(obs.step_count),retries=0,ids=[],cids=[],polled=False))
                job=self._cue_frames[fid]
                if job["step"]==int(obs.step_count):
                    job["early_projection"]=prior["pixel"]
                    self._route_log(obs,"early_relook_frame",frame=fid,source_frame=prior["fid"],mask_id=prior["mid"])
        return super()._process_queued_picks()

    def _nav_action(self,obs):
        self._early_memory()
        result=self._follow_early_return(obs)
        if result is not None:
            return result
        action=self._early_motion(obs)
        if action is not None:
            return action,False,False
        self._start_early_return(obs)
        return self._follow_early_return(obs) or super()._nav_action(obs)

    def _explore_action(self,obs):
        action=self._early_motion(obs)
        if action is not None:
            return action
        self._start_early_return(obs)
        result=self._follow_early_return(obs)
        return result[0] if result is not None else super()._explore_action(obs)

    def _adjustment_action(self,obs):
        action=self._early_motion(obs)
        return action if action is not None else super()._adjustment_action(obs)

    def _handle_scan(self,obs):
        action=self._early_motion(obs)
        return action if action is not None else super()._handle_scan(obs)

    def _record_and_update(self,obs,action):
        super()._record_and_update(obs,action)
        planned=getattr(self,"_early_applied",None)
        self._early_applied=None
        if planned and planned["step"]==int(obs.step_count):
            job=planned["job"]
            if int(action)==planned["action"]:
                job["turns"].append(int(action))
                self._early_new_view=dict(step=planned["step"],fid=job["fid"],mid=job["mid"],pixel=planned["pixel"])
                self._route_log(obs,"early_jepa_inplace_applied",frame=job["fid"],mask_id=job["mid"],action=int(action))


def activate(agent):
    config=json.loads((STAGE/"release_live.json").read_bytes())
    for name,expected in config["sha256"].items():
        assert sha256((STAGE/name).read_bytes()).hexdigest()==expected
    agent._early_focal=float(config["focal"])
    agent._early_mount_pitch=float(config["mount_pitch"])
    old=type(agent)
    agent.__class__=type("EarlyAppearanceSolAgent",(EarlyAppearance,old),{})
    agent.decision_loop.tools["pick_segment"]=agent._tool_pick_segment
