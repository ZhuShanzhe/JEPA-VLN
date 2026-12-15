"""Use the measured local point in native instance registration and planning."""
from hashlib import sha256
from unittest.mock import patch

import cv2
import numpy as np

from metric_instance_geometry import (MetricAnchor, MetricCameraMap, bridge_to_snapshot, camera_coordinates,
                                      matching_snapshot_frames, transform_point)
from same_snapshot_relook import STRIDE
from submap_snapshot import tag_snapshot_frames


def make_instance_visual_reference(frame, box):
    if box is None:
        return None
    x0,y0,x1,y1=map(int,box)
    image=frame.bundle.rgb
    h,w=image.shape[:2]
    pad=max(18,round((x1-x0)*.65))
    crop=image[max(0,y0-pad):min(h,y1+pad),max(0,x0-pad):min(w,x1+pad)]
    if not crop.size:
        return None
    encoded=[]
    for rgb in (image,crop):
        ok,packet=cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:
            return None
        encoded.append(packet.tobytes())
    return frame.bundle.step,tuple(encoded)


class NativeMetricAnchor:
    def _feed_frame(self,obs):
        episode=str(obs.episode_id)
        if getattr(self,"_metric_instance_episode",None)!=episode:
            self._metric_instance_episode=episode
            self._metric_instance_camera=MetricCameraMap()
            self._metric_instance_inputs={}
            self._metric_instance_anchors={}
            self._metric_instance_visual_refs={}
            self._metric_instance_frame_verified={}
            self._metric_instance_plan=None
            self._metric_planning_reference=None
        self._metric_instance_snapshot_cache=None
        result=super()._feed_frame(obs)
        bundle=self._capture_geometry.get(int(obs.step_count))
        if bundle is not None:
            self._metric_instance_camera.add(bundle,getattr(obs,"previous_action",None),-self._obstacle_down)
        return result

    def _read_metric_instance_snapshot(self):
        known=dict(getattr(self.client,"last_frame_snapshot_revision",None) or {})
        cached=self._metric_instance_snapshot_cache
        if cached is None or {k:v for k,v in cached[3].items() if k!="local_submap_only"}!=known:
            scale=self._metric_scale_value()
            try:
                frames=self.client.get_frame_points(stride=STRIDE)
            except (OSError, RuntimeError, TimeoutError):
                frames=[]
            revision=dict(getattr(self.client,"last_frame_snapshot_revision",None) or {})
            frames=frames or []
            tagged=tag_snapshot_frames(frames,revision)
            observations=matching_snapshot_frames(self._metric_instance_camera,frames,
                                                   self._geometry_frame_steps,scale,STRIDE)
            if tagged is not frames:
                old_valid=False
                if observations and scale:
                    camera=observations[0][1]
                    bridge=MetricAnchor(camera.pose[:3,3],camera.component,camera.bundle.step)
                    old_valid=bridge_to_snapshot(bridge,observations,scale)[0] is not None
                if not old_valid:
                    observations=matching_snapshot_frames(self._metric_instance_camera,tagged,
                                                           self._geometry_frame_steps,scale,STRIDE)
                    if observations:
                        fid=observations[0][0]
                        same=next(row["submap_id"] for row in tagged if row["frame_id"]==fid)
                        frames=[row for row in tagged if row["submap_id"]==same]
                        revision["local_submap_only"]=same
            self._metric_instance_snapshot_cache=frames or [],scale,observations,revision
        return self._metric_instance_snapshot_cache

    def _bind_instance_anchor(self,cid):
        from frame_binding import same_live_rgb

        if cid in self._metric_instance_anchors:
            return self._metric_instance_anchors[cid]
        fid,pixel,box=self._metric_instance_inputs[cid]
        step=self._geometry_frame_steps.get(fid)
        if step is None:
            step=getattr(self,"_cue_frames",{}).get(fid,{}).get("step")
        frame=self._metric_instance_camera.frames.get(step)
        if frame is None:
            return None
        surface=getattr(self,"_surface",{}).get(cid,{})
        mask=surface.get("mask") if surface.get("fid")==fid else None
        raw_digest=surface.get("raw_hash") if mask is not None else None
        verified=self._metric_instance_frame_verified.get(fid)
        if verified != (step,raw_digest):
            try:
                _,raw=self.client.get_frame_image(fid)
            except (OSError, RuntimeError, TimeoutError):
                return None
            if not raw or (raw_digest and sha256(raw).hexdigest()!=raw_digest):
                return None
            img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if img is None or not same_live_rgb(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),frame.bundle.rgb):
                return None
            self._metric_instance_frame_verified[fid]=(step,raw_digest)
        if isinstance(mask,np.ndarray) and mask.ndim==2:
            h,w=frame.bundle.rgb.shape[:2]
            mask=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            mask=None
        measured=self._metric_instance_camera.anchor(step,pixel,box,mask)
        if measured is not None:
            self._metric_instance_anchors[cid]=measured
            refs=getattr(self,"_metric_instance_visual_refs",None)
            if refs is None:
                refs=self._metric_instance_visual_refs={}
            saved=make_instance_visual_reference(frame,box)
            if saved is not None:
                refs[cid]=saved
        return measured

    def _project_instance(self,cid,snapshot):
        anchor=self._bind_instance_anchor(cid)
        if anchor is None:
            return None,"source_depth_or_original_rgb_unavailable"
        _,scale,observations,_=snapshot
        return bridge_to_snapshot(anchor,observations,scale) if scale is not None else (None,"scale_unavailable")

    def _ingest_semantic_hits(self,observation,hits,select=True):
        substitutions=[]
        for hit in hits:
            cid=hit.get("candidate_id")
            fid=hit.get("frame_id")
            pixel=hit.get("pixel_norm")
            if pixel is None:
                pixel=hit.get("pixel")
            if cid and type(fid) is int and pixel is not None and hit.get("point") is not None:
                self._metric_instance_inputs[cid]=(fid,pixel,hit.get("bbox"))
                point,reason=self._project_instance(cid,self._read_metric_instance_snapshot())
                self._route_log(observation,"metric_instance_registration",candidate=cid,frame=fid,
                                projected=point is not None,reason=reason)
                if point is not None:
                    hit=dict(hit,point=point.tolist())
            substitutions.append(hit)
        return super()._ingest_semantic_hits(observation,substitutions,select)

    def _metric_node_observations(self,node):
        return [row for oid in node.observation_ids
                for row in [self.instance_store.get_observation(oid)]
                if row is not None and row.candidate_id in self._metric_instance_inputs]

    def _compare(self,oid,iid):
        evidence=super()._compare(oid,iid)
        if evidence.get("relation")!="unknown" or not hasattr(self,"_metric_instance_inputs"):
            return evidence
        review=self._sol_pair_review(oid,iid)
        if not (review and review.get("relation")=="same" and
                review.get("old_evidence")==review.get("new_evidence")=="object" and
                review.get("new_part_bound")):
            return evidence
        current=self.instance_store.get_observation(oid)
        existing=self.instance_store.get(iid)
        if current is None or existing is None or current.candidate_id not in self._metric_instance_inputs:
            return evidence
        # Use the same original observation the visual identity review compared.
        source=self.instance_store.get_observation(existing.observation_ids[0]) if existing.observation_ids else None
        if source is None or source.candidate_id not in self._metric_instance_inputs:
            return evidence
        old=self._bind_instance_anchor(source.candidate_id)
        new=self._bind_instance_anchor(current.candidate_id)
        if old is None or new is None or old.component!=new.component or old.source_step==new.source_step:
            return evidence
        distance=float(np.linalg.norm(old.point-new.point))
        if not np.isfinite(distance) or distance>.32:
            return evidence
        return dict(relation="same",reason="source_bound_visual_and_local_rgbd_agree",
                    local_point_gap_m=distance)

    def _refresh_memory_candidates(self,instance_ids=None):
        if not hasattr(self,"_metric_instance_inputs") or not self._metric_instance_inputs:
            return super()._refresh_memory_candidates(instance_ids)
        chosen=None if instance_ids is None else set(map(int,instance_ids))
        nodes=[node for node in self.instance_store.nodes if chosen is None or node.iid in chosen]
        by_node=[(node,self._metric_node_observations(node)) for node in nodes]
        ordinary=[node.iid for node,rows in by_node if not rows]
        if ordinary:
            super()._refresh_memory_candidates(ordinary)
        for node,rows in by_node:
            for row in rows:
                point,_=self._project_instance(row.candidate_id,self._read_metric_instance_snapshot())
                if point is not None:
                    self.instance_store.refresh_observation_point(row,self._aligned_point(point))

    def _metric_instance_target(self,node,snapshot):
        rows=self._metric_node_observations(node)
        if not rows:
            # Source-less observations from legacy tasks use the original path.
            return None,None,"legacy_source"
        available=[]
        reason="metric_evidence_unavailable"
        for row in rows:
            point,reason=self._project_instance(row.candidate_id,snapshot)
            if point is not None:
                available.append((self._metric_instance_anchors[row.candidate_id],point,row.candidate_id))
        if not available:
            return None,None,reason
        available.sort(key=lambda x:x[0].source_step,reverse=True)
        newest,point,cid=available[0]
        if any(np.linalg.norm(newest.point-old.point)>.32 for old,_,_ in available[1:]):
            return None,None,"cross_view_instance_position_conflict"
        return point,cid,"metric_position_verified"

    def _apply_metric_follower_pose(self,frame,reference,scale):
        from agents import navigator

        _,local_ref,map_ref=reference
        if frame is None or frame.component!=local_ref.component or self.follower is None:
            return False
        pose=np.eye(4)
        pose[:3,:3]=map_ref[:3,:3] @ local_ref.pose[:3,:3].T @ frame.pose[:3,:3]
        camera_shift=camera_coordinates(local_ref.pose,frame.pose[:3,3])
        pose[:3,3]=transform_point(map_ref,camera_shift/scale)
        self.follower.x,self.follower.y,self.follower.yaw=navigator.pose_to_yaw_2d(pose,self.align_R)
        return True

    def _refresh_anchor(self,poses,frame_ids):
        result=super()._refresh_anchor(poses,frame_ids)
        current=getattr(self,"_metric_planning_reference",None)
        if current is not None:
            self._apply_metric_follower_pose(*current)
        return result

    def _clear_current_target(self):
        self._metric_instance_plan=None
        return super()._clear_current_target()

    def _plan_to_target(self,observation):
        active=getattr(self,"target_instance_id",None)
        if active is None or not hasattr(self,"_metric_instance_inputs"):
            return super()._plan_to_target(observation)
        node=self.instance_store.get(active)
        if node is None or not self._metric_node_observations(node):
            return super()._plan_to_target(observation)
        self._metric_instance_plan=None
        snapshot=self._read_metric_instance_snapshot()
        point,cid,reason=self._metric_instance_target(node,snapshot)
        if point is None:
            if self.follower is not None:
                self.follower.set_path(None)
            self._note_plan_block(reason)
            self._route_log(observation,"metric_instance_plan_blocked",instance=active,reason=reason)
            return False
        frames,scale,observations,revision=snapshot
        live=self._metric_instance_camera.frames.get(int(observation.step_count))
        if live is None or live.component!=observations[0][1].component:
            self._note_plan_block("local_camera_tracking_unavailable")
            return False
        self.target_point=point
        self._metric_planning_reference=live,observations[0],scale
        original_id=self.target_candidate_id
        self.target_candidate_id=None  # Prevent a second legacy point lookup in the native planner.
        try:
            with patch.object(self.client,"get_frame_points",lambda stride=STRIDE:frames):
                success=super()._plan_to_target(observation)
        finally:
            self.target_candidate_id=original_id
            self._metric_planning_reference=None
        current_scale=self._metric_scale_value()
        if success and (current_scale is None or not np.isclose(current_scale,scale,rtol=.05)):
            self.follower.set_path(None)
            self._note_plan_block("metric_scale_changed_during_plan")
            success=False
        if success:
            self._metric_instance_plan=dict(iid=active,cid=cid,reference=observations[0],scale=scale,
                revision=revision,
                observations={row.candidate_id for row in self._metric_node_observations(node)})
        self._route_log(observation,"metric_instance_plan",instance=active,candidate=cid,
                        camera_frame=observations[0][0],success=success)
        return success

    def _nav_action(self,observation):
        active=getattr(self,"target_instance_id",None)
        if active is not None and hasattr(self,"_metric_instance_inputs"):
            node=self.instance_store.get(active)
            if node is not None and self._metric_node_observations(node):
                plan=self._metric_instance_plan
                live=self._metric_instance_camera.frames.get(int(observation.step_count))
                ready=(plan is not None and plan["iid"]==active and live is not None
                       and plan["reference"][1].component==live.component)
                if ready:
                    revisions=getattr(self.client,"last_frame_snapshot_revision",None) or {}
                    known={row.candidate_id for row in self._metric_node_observations(node)}
                    keys=("num_submaps","num_loop_closures")
                    if (any(revisions.get(k)!=plan["revision"].get(k) for k in keys)
                            or known!=plan["observations"]):
                        ready=False
                if not ready:
                    if not self._plan_to_target(observation):
                        return None,False,False
                    plan=self._metric_instance_plan
                self._apply_metric_follower_pose(live,plan["reference"],plan["scale"])
                # The validated footprint and the follower must stay in the
                # same map. Revisions are accepted by re-planning, not by
                # silently moving just the follower to a different map.
                with patch.object(self.client,"get_all_poses",lambda:(None,None)):
                    return super()._nav_action(observation)
        return super()._nav_action(observation)


def install_native_metric_anchor(agent):
    agent.__class__=type("NativeMetricInstanceAgent",(NativeMetricAnchor,type(agent)),{})

