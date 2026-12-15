"""Give any pending visual review a bounded turn to reacquire missing geometry."""
from hashlib import sha256
import math
import subprocess

import cv2
import numpy as np

from confirmation_priority import evidence_needed, needs_map_evidence, upper_evidence_action
from obstacle_detour import clearance_patch
from same_snapshot_relook import STRIDE, SUSPEND
from unselected_relook import cue_box, observation_key

DEPTH_MAX = 10.0
CAMERA_HFOV = 120.0


def motion_region(box):
    """Rasterize a visual pointer for view planning only."""
    region=np.zeros((518,518),dtype=bool)
    left,top,right,bottom=np.rint(np.asarray(box)*518).astype(int)
    region[top:bottom,left:right]=True
    return region


def raw_depth_for(obs, raw):
    from frame_binding import same_live_rgb, vggt_rgb

    if obs.depth is None or obs.rgb is None or not raw:
        return None
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    depth=np.asarray(obs.depth).squeeze()
    if (image is None or depth.ndim!=2 or depth.shape!=obs.rgb.shape[:2]
            or not same_live_rgb(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),vggt_rgb(obs.rgb))):
        return None
    finite=depth[np.isfinite(depth)]
    # This pinned simulator sensor emits normalized depth at the RGB camera pose.
    if not finite.size or finite.min()<0 or finite.max()>1.001:
        return None
    return np.asarray(depth,dtype=np.float32)*DEPTH_MAX


def depth_view(frame,job,scale):
    """Use the measured depth for pixels that are bound to this exact RGB."""
    from sensor_bridge import rgb_aligned

    depth=job.get("bound_depth")
    if depth is None or sha256(job["orig"]).hexdigest()!=job["raw_hash"] or not 0<scale<20:
        return None
    raw=cv2.imdecode(np.frombuffer(job["orig"],np.uint8),cv2.IMREAD_COLOR)
    if raw is None or raw.shape[:2]!=(518,518):
        return None
    rgb=cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
    if not rgb_aligned(frame,rgb,STRIDE):
        return None
    camera=np.asarray(frame["pose"],dtype=float).copy()
    if camera.shape!=(4,4) or not np.isfinite(camera).all():
        return None
    u,_,vt=np.linalg.svd(camera[:3,:3])
    rotation=u@vt
    if np.linalg.det(rotation)<=0:
        return None
    camera[:3,:3]=rotation
    side=518
    z=cv2.resize(depth,(side,side),interpolation=cv2.INTER_NEAREST)[::STRIDE,::STRIDE]
    z=np.where(np.isfinite(z)&(z>.18)&(z<7.5),z/scale,np.nan)
    y,x=np.mgrid[0:side:STRIDE,0:side:STRIDE]
    focal=side/(2*math.tan(math.radians(CAMERA_HFOV/2)))
    intrinsic=np.array([[focal,0.,side/2],[0.,focal,side/2],[0.,0.,1.]])
    cloud=np.stack([(x+.5-side/2)*z/focal,(y+.5-side/2)*z/focal,z],axis=-1)
    return dict(grid=cloud@rotation.T+camera[:3,3],c2w=camera,K=intrinsic,stride=STRIDE)


class ReacquireRelook:
    def _process_queued_picks(self):
        result=super()._process_queued_picks()
        obs=self._last_observation
        if obs is None:
            return result
        for job in self._hint_pool().values():
            if job.get("bound_depth") is not None:
                continue
            item=self._cue_frames.get(job["frame"],{})
            if item.get("step")==int(obs.step_count):
                depth=raw_depth_for(obs,job["orig"])
                if depth is not None:
                    job["bound_depth"]=depth
                    self._route_log(obs,"reacquire_depth_bound",source_frame=job["frame"],basis="same_step_rgbd")
        return result

    def _frozen_source_geometry(self,obs,job,frame,revision):
        geom=super()._frozen_source_geometry(obs,job,frame,revision)
        if geom is not None:
            return geom
        scale=self._metric_scale_value()
        fitted=depth_view(frame,job,float(scale)) if scale else None
        if fitted is None:
            return None
        old=getattr(self,"_surface_identity_snapshot",{})
        fid=job["frame"]
        self._surface_identity_snapshot=dict(token=(str(obs.episode_id),int(obs.step_count)),
            frames={fid:frame},views={fid:(job["raw_hash"],fitted)},revision=revision)
        # Skip the legacy geometry fetch; use the already bound frame view.
        from unselected_relook import UnselectedRelook
        try:
            geom=UnselectedRelook._view_geometry(self,obs,job)
        finally:
            self._surface_identity_snapshot=old
        if geom is not None:
            self._route_log(obs,"reacquire_geometry_from_sensor",source_frame=fid,revision=revision)
        return geom

    def _available_review_sources(self,obs):
        hints=list(self._hint_pool().values())
        # The white-door style queues already bind the source mask and image. Those
        # uncertainty and identity entries can also ask for more sensor evidence.
        extra=[]
        for key,j in self._memory(obs).items():
            if not self._retain_is_open(j) or j.get("active_reacquire"):
                continue
            ys,xs=np.nonzero(j["mask"])
            if not len(xs):
                continue
            center=np.array([np.median(xs),np.median(ys)])
            idx=int(np.argmin((xs-center[0])**2+(ys-center[1])**2))
            xy=(np.array([xs[idx]+.5,ys[idx]+.5])*1000/518).tolist()
            extra.append(dict(j,raw_hash=sha256(j["orig"]).hexdigest(),xy=xy,
                              cue="an unresolved source-linked instance",source_ref=j,unselected=True))
        for j in getattr(self, '_early_views', {}).values():
            if j['status'] not in ('waiting','remembered'):
                continue
            x0,y0,x1,y1 = j['box']
            extra.append(dict(frame=j['fid'],mask_id=j['mid'],orig=j['source'],step=j['step'],
                              raw_hash=j['digest'],xy=[500*(x0+x1),500*(y0+y1)],box=j['box'],status='waiting',
                              reason='missing_geometry',cue='visible object awaiting aligned geometry',
                              source_ref=j,unselected=True))
        def eligible(j):
            return (observation_key(j) not in self._acquire_used and
                    j.get("status") in ("waiting","unmapped"))
        return sorted([j for j in hints+extra if eligible(j)],
                      key=lambda j:(j.get("mask") is None,j.get("source_ref") is not None,-j["step"]))

    def _acquire_state(self,obs):
        owner=(str(obs.episode_id),obs.goal_text)
        if getattr(self,"_acquire_owner",None)!=owner:
            self._acquire_owner=owner
            self._acquire_lease=None
            self._acquire_used=set()
            self._acquire_slot=-1
            self._acquire_defer_capture=None

    def _make_fresh_candidate(self,obs,lease):
        fid=self._tool_capture_frame().get("frame_id")
        if fid is None:
            return None,None,None
        hdr,raw=self.client.get_frame_image(fid)
        depth=raw_depth_for(obs,raw)
        meta,overlay=self.client.som_segment(fid)
        if not hdr.get("found") or not raw:
            return None,None,None
        allowed={m["mask_id"]:m for m in meta.get("masks",[])} if overlay and meta.get("frame_id")==fid else {}
        original=lease["original"]
        gap = lease.get("last_geometry_failure")
        prompt=(f"Task: {obs.goal_text}. First confirm or rule out this suspected instance. "
                f"Evidence still needed: {evidence_needed(gap)}. "
                "The available sensors and map can supply evidence; a missing map entry is not a rejection. "
                "For a missing snapshot select refresh_map, for missing scale or pose select parallax "
                "only if the same cue is visible and a short displacement would help, otherwise select reframe. "
                "Use exclude only for a definite visual contradiction on this particular candidate. "
                f"Current RGB has aligned live depth: {depth is not None}. "
                "The first image is an older view of an unresolved clue. "
                f"Its approximate source pixel is {original['xy']} on a 0–1000 scale. "
                f"The clue was described as {original.get('cue','an uncertain object')}. "
                "The other images are the current RGB and its numbered SAM masks. "
                "If the same suspected object or a distinctive corresponding part is visible, give "
                "a mask ID covering it if available. If no mask fits, give a tight normalized box for "
                "the suspected part in this current image and describe the shared physical cue. "
                "Use null for both when you cannot recover the same clue. "
                'Return JSON {"mask_id":integer or null,"box":[x0,y0,x1,y1] or null,'
                '"cue":"shared physical detail or empty",'
                '"assessment":"uncertain or definitely_not_target",'
                '"evidence_action":"refresh_map, parallax, reframe or exclude",'
                '"evidence_reason":"what is missing and what this would add"}. Box coordinates are 0-1000.')
        images=[("older_unconfirmed_rgb",original["orig"]),("current_rgb",raw)]
        if allowed:
            images.append((f"som_{fid}",overlay))
        reply=self._chat(obs,dict(fid=fid,step=int(obs.step_count),goal=obs.goal_text),
                         "reacquire_source_view",prompt,images)
        lease["upper_evidence_reply"] = reply
        reply=reply if isinstance(reply,dict) else {}
        if upper_evidence_action(reply, gap, live_bound=False, live_cue=False,
                                 forward_clear=False) == "exclude":
            return None,None,depth
        mid=reply.get("mask_id")
        if type(mid) is int and mid in allowed and str(reply.get("cue") or "").strip():
            if fid == original["frame"] and mid == original.get("mask_id"):
                same_box = cue_box(allowed[mid].get("bbox"))
                return None,(raw,same_box) if same_box is not None else None,depth
            # Hold exact input and mask index; it must be mapped before a movement plan uses it.
            j=dict(frame=fid,orig=raw,raw_hash=sha256(raw).hexdigest(),mask_id=mid,
                   overlay_hash=sha256(overlay).hexdigest(),bound_depth=depth,xy=list(allowed[mid]["centroid"]),
                   cue=str(reply["cue"])[:180],step=int(obs.step_count),status="unmapped",
                   unselected=True,identity=None,queue_group=original['queue_group'],source_ref=original)
            bounds=allowed[mid].get('bbox')
            if bounds is not None:
                j['box']=cue_box(list(bounds))
            self._hint_pool()[observation_key(j)]=j
            self.client.flush_map()
            self._route_log(obs,"reacquire_fresh_source",source_frame=fid,old_frame=original["frame"],mask_id=mid)
            return j,None,depth
        box=cue_box(reply.get('box'))
        if box is not None and str(reply.get('cue') or '').strip():
            return None,(raw,box),depth
        return None,None,depth

    def _jepa_acquire_turn(self, obs, raw, box, lease):
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            return None
        l,t,r,b=np.rint(np.asarray(box)*np.tile(image.shape[1::-1],2)).astype(int)
        if r-l<3 or b-t<3:
            return None
        pitch=self._early_mount_pitch+30*(self.calibrator.actions.count(4)-self.calibrator.actions.count(5))
        # Score only rotations supported by the live RGB bearing. This box
        # supplies a view cue, never a segmentation or an instance proposal.
        job=dict(box=box,crop=cv2.cvtColor(image[t:b,l:r],cv2.COLOR_BGR2RGB),
                 turns=[],source_pitch=pitch,focal=self._focal())
        try:
            ranked=self._view_rank_without_depth(job)
        except (OSError,RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as error:
            self._route_log(obs,'queued_relook_jepa_acquire_unavailable',reason=type(error).__name__)
            return None
        visited=lease.setdefault('view_directions',set())
        yaw=getattr(self,'_obstacle_heading',0)
        visited.add((yaw,pitch))
        offsets={2:(1,0),3:(-1,0),4:(0,30),5:(0,-30)}
        for option in sorted(ranked.get('options',[]),key=lambda row:-row['score']):
            action=option['action']
            if action in offsets:
                dy,dp=offsets[action]
                if ((yaw+dy)%12,pitch+dp) not in visited:
                    self._route_log(obs,'queued_relook_jepa_acquire',action=action,score=option['score'])
                    return action
        return None

    def _dispatch_confirmation_view(self,obs,lease,job):
        self.target_instance_id = self.target_candidate_id = None
        self._selected_evidence = None
        self._metric_replan_required = False
        self.mode = "nav"
        job.update(status="returning",started=int(obs.step_count),saved=lease["saved"],
                   recent_actions=[],snapshot_direct=True,unselected=True)
        self._returning = job
        self._hint_returns += 1
        self._acquire_used.add(observation_key(lease["original"]))
        self._acquire_lease = None
        return super()._nav_action(obs)[0]

    def _evidence_parallax_clear(self,obs):
        depth = getattr(self, "_obstacle_depth", None)
        if depth is None:
            return False
        cells = clearance_patch(depth,self._obstacle_camera_height,math.radians(self._obstacle_down),
                                self._room_camera_hfov,self._obstacle_body_radius,self._obstacle_body_height)
        return self._can_move_heading(obs,cells,0) == "clear"

    def _complete_acquire(self,obs,lease,reason):
        self._acquire_lease=None
        self.__dict__.update(lease["saved"])
        # Both native path followers predate the interruption. Rebuild from live pose.
        self._metric_replan_required=self.target_point is not None
        self._explore_follower=None
        if self._adjusting and self.target_point is not None:
            self._adjusting=False
        self._route_log(obs,"reacquire_resume_native",source_frame=lease["original"]["frame"],
                        target=self.target_instance_id,steps=lease["moves"],reason=reason)

    def _service_reacquire(self,obs):
        self._acquire_state(obs)
        self._memory(obs)
        step=int(obs.step_count)
        if self._acquire_slot==step:
            return None
        self._acquire_slot=step
        lease=self._acquire_lease
        if self._registered_leg():
            if lease is not None and hasattr(self,"_continue_local"):
                self._complete_acquire(obs,lease,"registered_leg")
            return None
        if self._returning is not None and self._returning.get("snapshot_direct"):
            return super()._nav_action(obs)[0]
        if self._last_motion_failed or self._nav_recovery_queue or self._explore_recovery_queue:
            if lease:
                self._complete_acquire(obs,lease,"native_collision_recovery")
            return None
        if lease is None:
            if self._returning is not None:
                return None
            j=self._select_relook(obs,self._available_review_sources(obs))
            if j is None:
                return None
            saved={k:getattr(self,k) for k in (*SUSPEND,"_adjusting","_scanning")}
            source=j
            if j.get('intake')=='sol_without_sam' and j.get('box'):
                # The region provides a bearing on a strictly RGB-bound map.
                # Only a fresh native SAM selection can become a candidate.
                source=dict(j,cid=f"visual_cue_{j['frame']}",unselected=True,
                            mask=motion_region(j['box']),motion_region_only=True)
            lease=dict(original=j,source=source,saved=saved,moves=0,started=step)
            self._acquire_lease=lease
            self._adjusting=self._scanning=False
            self._route_log(obs,"reacquire_interrupt",source_frame=j["frame"],target=saved["target_instance_id"])
        j=lease["source"]
        if "local" in lease:
            return self._continue_local(obs,lease)
        if not self._can_relook(obs,j,continuing=True):
            self._complete_acquire(obs,lease,'shared_cue_budget')
            return None
        failure = ("missing_geometry" if needs_map_evidence(j.get("reason")) or
                   j.get("mask_id") is not None else "no_observation_pose")
        if j.get("mask") is not None:
            snapshot=self._read_relook_snapshot()
            failure = "snapshot_unavailable"
            # First let the chain finish the original frame's pending map work.
            if (snapshot is None or j["frame"] not in snapshot[1]) and j["frame"] not in lease.setdefault("map_refresh", set()):
                lease["map_refresh"].add(j["frame"])
                self.client.flush_map()
                snapshot = self._read_relook_snapshot()
            if snapshot is not None:
                try:
                    failure=self._same_snapshot_plan(obs,j,snapshot)
                except (OSError,RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as error:
                    failure=type(error).__name__
                if failure is None:
                    return self._dispatch_confirmation_view(obs,lease,j)
                self.__dict__.update({k:lease["saved"][k] for k in SUSPEND})
        lease["last_geometry_failure"] = failure
        self._route_log(obs,"confirmation_evidence_pending",source_frame=j["frame"],
                        reason=failure,needed=evidence_needed(failure))
        # Try the currently observed view, using the upper model to find a genuine
        # corresponding clue or request a small, safe acquisition action.
        lease["upper_evidence_reply"] = None
        fresh,pointing,live_depth=self._make_fresh_candidate(obs,lease)
        reply = lease["upper_evidence_reply"]
        request = upper_evidence_action(reply, failure, live_bound=live_depth is not None,
                                        live_cue=bool(fresh is not None or pointing is not None),
                                        forward_clear=self._evidence_parallax_clear(obs)
                                        if isinstance(reply, dict) and reply.get("evidence_action") == "parallax" else False)
        if request == "exclude":
            self._acquire_used.add(observation_key(lease["original"]))
            self._complete_acquire(obs,lease,"upper_visual_exclusion")
            return None
        self._route_log(obs,"confirmation_upper_evidence",source_frame=j["frame"],
                        requested=(reply or {}).get("evidence_action") if isinstance(reply,dict) else None,
                        allowed=request,needed=evidence_needed(failure))
        if (hasattr(self,"_start_local") and needs_map_evidence(failure) and live_depth is not None
                and isinstance(reply,dict) and reply.get("evidence_action")=="parallax"
                and str(reply.get("evidence_reason") or "").strip()):
            image_pair=(fresh["orig"],fresh["box"]) if fresh and fresh.get("box") else pointing
            if image_pair is not None:
                cmd=self._start_local(obs,lease,image_pair,live_depth)
                if cmd is not None or self._acquire_lease is None:return cmd
        if request == "refresh_map" and j["frame"] not in lease.setdefault("map_refresh", set()):
            lease["map_refresh"].add(j["frame"])
            self.client.flush_map()
            refreshed = self._read_relook_snapshot()
            if refreshed is not None and j.get("mask") is not None:
                try:
                    failure = self._same_snapshot_plan(obs,j,refreshed)
                except (OSError,RuntimeError,ValueError,StopIteration,subprocess.SubprocessError) as error:
                    failure = type(error).__name__
                if failure is None:
                    return self._dispatch_confirmation_view(obs,lease,j)
                self.__dict__.update({k:lease["saved"][k] for k in SUSPEND})
        if fresh is not None:
            fresh["translate_after_review"] = bool(lease["original"].get("translate_after_review"))
            lease["source"]=fresh
            # While the verified mask is entering the map, JEPA can score
            # complementary in-place views on the newly selected region.
            pointing=(fresh['orig'],fresh['box']) if fresh.get('box') else None
        if pointing is None and j.get('box') and raw_depth_for(obs,j['orig']) is not None:
            pointing=(j['orig'],j['box'])
        if pointing:
            box=pointing[1]
            self._observe_review_framing(lease['original'],(box[2]-box[0])*(box[3]-box[1]))
        action = request if request == 1 else (self._jepa_acquire_turn(obs,*pointing,lease) if pointing else None)
        if action is None and lease["original"].get("translate_after_review") and not lease.get("clearance_probe"):
            from conflict_view import clearance_review
            action=clearance_review(self._low_map,self._low_pose,self._obstacle_down)
            if action is not None:
                lease["clearance_probe"]=True
                self._route_log(obs,"conflict_acquire_path_evidence",source_frame=lease["original"]["frame"])
        if action is None:
            reason = ("upper_evidence_unavailable" if reply is None else
                      "map_evidence_pending" if needs_map_evidence(failure) else "upper_no_safe_new_evidence")
            self._complete_acquire(obs,lease,reason)
            return None
        if not self._relook_motion(obs,j,action):
            self._complete_acquire(obs,lease,"shared_cue_budget")
            return None
        lease["moves"]+=1
        self._route_log(obs,"reacquire_acquisition_action",source_frame=j["frame"],action=action)
        return action

    def _nav_action(self,obs):
        if self._returning is not None and self._returning.get("snapshot_direct"):
            return super()._nav_action(obs)
        action=self._service_reacquire(obs)
        return (action,False,False) if action is not None else super()._nav_action(obs)

    def _choose_high_level_target(self,obs,*args,**kwargs):
        action=self._service_reacquire(obs)
        return action if action is not None else super()._choose_high_level_target(obs,*args,**kwargs)

    def _explore_action(self,obs):
        action=self._service_reacquire(obs)
        return action if action is not None else super()._explore_action(obs)

    def _adjustment_action(self,obs):
        action=self._service_reacquire(obs)
        return action if action is not None else super()._adjustment_action(obs)

    def _handle_scan(self,obs):
        action=self._service_reacquire(obs)
        return action if action is not None else super()._handle_scan(obs)

    def _capture_return(self,obs,job):
        captured=super()._capture_return(obs,job)
        if captured and job.get("snapshot_direct"):
            step=int(obs.step_count)
            frame=next((f for f in self._cue_frames.values()
                        if f.get("step")==step and f.get("retained_return",{}).get("source")==job["frame"]),None)
            if frame is not None and frame.get("phase")=="select":
                self._review_source(obs,frame)
                if frame.get("phase")=="pick":
                    self._submit_pick(obs,frame)
                    self.client.flush_map()
                self._route_log(obs,"reacquire_fresh_review_finished",source_frame=job["frame"],
                                fresh_frame=frame["fid"],next_phase=frame.get("phase"))
        return captured


def install_reacquire(agent):
    agent.__class__=type("GeneralReacquireRelookAgent",(ReacquireRelook,type(agent)),{})
