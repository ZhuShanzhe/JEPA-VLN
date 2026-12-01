"""Keep a pending inspection alive while collecting missing source geometry."""
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"relocalization_revisit_20261201"))
from recovery_agent import RecoveringRevisitAgent,sensor_bridge
from persistent_agent import category,overlap,projected_box,usable_box
from pending_picks import PendingPicks,equivalent_ids,mask_signature
from source_evidence import read_source,refresh_masked_point,source_packet


class InstanceEvidenceAgent(RecoveringRevisitAgent):
    def _review_init(self):
        super()._review_init()
        self._ev_phase=None
        self._ev_capture_requested=False
        self._ev_picks=PendingPicks()
        self._ev_pending_evidence=set()
        self._ev_mask_depth={}
        self._ev_source_matches={}
        self._ev_last_lead_step=None

    def _tool_pick_segment(self,frame_id,mask_ids,query="",goal_index=None):
        if isinstance(mask_ids,(list,tuple)) and mask_ids:
            try:
                key=self._ev_picks.key(int(frame_id),[int(m) for m in mask_ids][:16],
                                       str(query)[:300],self._validate_goal_index(goal_index))
            except (TypeError,ValueError):
                key=None
            if key in self._ev_picks.items:
                return {"queued":True,"frame_id":key[0],"repeat":True,
                        "next":"The existing request remains queued for this frame."}
        out=super()._tool_pick_segment(frame_id,mask_ids,query,goal_index)
        if out.get("queued"):
            frame=int(out["frame_id"])
            request=self._queued_picks.pop(frame)
            # On this path the segmentation has just been confirmed cached by native pick.
            # Save only selected metadata so a regenerated mask can be checked after eviction.
            try:
                meta,_=self.client.som_segment(frame)
                masks={int(row["mask_id"]):mask_signature(row) for row in meta.get("masks",[])}
                expected=[masks.get(i) for i in request["mask_ids"]]
                if all(s is not None for s in expected):
                    request["mask_signatures"]=expected
            except (OSError,RuntimeError,EOFError,TimeoutError) as exc:
                self._rv_log(self._last_observation,None,"pick_metadata_unavailable",reason=type(exc).__name__)
            self._ev_picks.add(frame,request)
        return out

    def _pick_with_cache_recovery(self,frame,request):
        response=self.client.pick_segment(frame,request["mask_ids"])
        expected=request.get("mask_signatures")
        if response.get("error_code")!="SOM_CACHE_MISS" or not expected or request["refreshed"]:
            return response
        meta,_=self.client.som_segment(frame)
        rematched=equivalent_ids(expected,meta.get("masks",[]))
        if rematched is None:
            return {"error":"The refreshed segmentation did not uniquely match the selected masks. Select again from the source view.",
                    "error_code":"PICK_MASK_IDENTITY_UNRESOLVED"}
        request["refreshed"]=True
        request["mask_ids"]=rematched
        self._rv_log(self._last_observation,None,"pick_segmentation_restored",masks=len(rematched))
        return self.client.pick_segment(frame,rematched)

    def _process_queued_picks(self):
        super()._process_queued_picks()
        if not self._ev_picks.items:
            return
        current,_=self._frame_ids_from_feed()
        obs=self._last_observation
        ready=lambda frame:self._frame_registration_ready(frame,current)
        for fid,entry,resp in self._ev_picks.drain(int(obs.step_count),ready,self._pick_with_cache_recovery):
            if resp.get("error"):
                self._queued_pick_results.append(dict(frame_id=fid,failed=True,error=str(resp["error"])[:160]))
                self._rv_log(obs,None,"pick_evidence_unavailable",reason=resp.get("error_code","backend_error"))
            else:
                out=self._register_picked_candidates(resp,entry.get("query") or "",entry.get("goal_index"))
                self._queued_pick_results.append(dict(frame_id=fid,out=out))
                self._rv_log(obs,None,"pick_evidence_delivered",proposals=len(out.get("proposals") or []))

    def _start_inspection(self,obs,iid):
        started=super()._start_inspection(obs,iid)
        if started:
            self._ev_phase=None
            self._ev_capture_requested=False
        return started

    def _current_packet(self,obs,node):
        packet,reason=super()._current_packet(obs,node)
        if packet is None:
            self._preserve_live_leads(obs,node)
        if self._ev_capture_requested:
            self._ev_capture_requested=False
            if packet is not None and packet.get("source")!="vggt_current_frame":
                fresh,why=self._capture_current(obs,node)
                self._rv_log(obs,node.iid,"source_recapture",reason=why)
                if fresh is not None:
                    return fresh,"ok"
        return packet,reason

    def _preserve_live_leads(self,obs,node):
        """Keep an unbound current detection in its own frame before turning away."""
        step=int(obs.step_count)
        if self._ev_last_lead_step==step or self._rv_bound.get((step,node.iid),(False,))[0]:
            return
        if self._rv_current is None or self._rv_current[0]!=step:
            return
        _,_,_,boxes=self._rv_current
        leads=[(box,conf) for box,conf in sorted(boxes,key=lambda row:-row[1])
               if conf>=.52 and usable_box(SimpleNamespace(frame_id=0,bbox=box))][:2]
        if not leads:
            return
        info=self._last_feed_info or {}
        capture=getattr(self,"_last_capture",None)
        if capture and capture.get("step")==step:
            fid=capture.get("frame_id")
        else:
            fid=info.get("frame_id") if info.get("is_keyframe") else None
            if fid is not None:
                try:
                    stored=read_source(self.client,int(fid))
                except (OSError,RuntimeError,EOFError,TimeoutError,cv2.error) as exc:
                    self._rv_log(obs,node.iid,"lead_frame_read_unavailable",reason=type(exc).__name__)
                    stored=None
                if stored is None:
                    fid=None
                else:
                    a=cv2.resize(stored,(48,48),interpolation=cv2.INTER_AREA).astype(np.int16)
                    b=cv2.resize(obs.rgb[...,:3],(48,48),interpolation=cv2.INTER_AREA)
                    if np.abs(a-b).mean()>3.:
                        fid=None
            if fid is None:
                fid=self._tool_capture_frame().get("frame_id")
        if fid is None:
            self._rv_log(obs,node.iid,"independent_lead_not_saved",reason="no_capture_receipt")
            return
        self._ev_last_lead_step=step
        for index,(box,score) in enumerate(leads):
            if any(v["frame_id"]==fid and overlap(v["box"],box)>=.60 for v in self._rv_raw.values()):
                continue
            self._rv_raw[(int(fid),index)]=dict(frame_id=int(fid),step=step,box=tuple(map(float,box)),confidence=float(score))
            if len(self._rv_raw)>8:
                del self._rv_raw[next(iter(self._rv_raw))]
            self._rv_log(obs,node.iid,"independent_live_lead_saved",confidence=round(float(score),3))

    def _reference_visual_match(self,rec,rgb,label):
        if not label:
            return True
        key=(rec.oid,rec.frame_id,label)
        if key not in self._ev_source_matches:
            if len(self._ev_source_matches)>=16:
                del self._ev_source_matches[next(iter(self._ev_source_matches))]
            image=cv2.resize(rgb,(518,518),interpolation=cv2.INTER_AREA)
            boxes=self._control_vision._boxes(image,label)
            self._ev_source_matches[key]=any(conf>=.40 and overlap(rec.bbox,box)>=.35 for box,conf in boxes)
        return self._ev_source_matches[key]

    def _live_box(self,obs,node,records):
        label=category(obs.goal_text) or category(node.text)
        if not label:
            return None
        if self._rv_current is None or self._rv_current[:2]!=(int(obs.step_count),label):
            image=cv2.resize(np.asarray(obs.rgb)[...,:3],(518,518),interpolation=cv2.INTER_AREA)
            self._rv_current=int(obs.step_count),label,image,self._control_vision._boxes(image,label)
        _,_,image,boxes=self._rv_current
        identified=[]
        for rec in records:
            old=self._source(rec)
            if old is None:
                continue
            box=np.asarray(rec.bbox,float)
            equal=float(np.abs(old[::8,::8].astype(float)-image[::8,::8]).mean())<=3.
            projected=box if equal else projected_box(old,box,image)
            if projected is None:
                continue
            for current,confidence in boxes:
                if confidence>=.40 and overlap(projected,current)>=.35:
                    identified.append((overlap(projected,current),confidence,current,rec))
        return max(identified,key=lambda row:row[:2])[2:] if identified else None

    def _probe_reference(self,obs,node,packet,order):
        revision=packet["map_revision"]
        frames=self.client.get_frame_points(stride=6)
        if self.client.last_frame_snapshot_revision!=revision:
            return None,"different_source_revision"
        lookup={int(f["frame_id"]):f for f in frames}
        scale=packet["scale"]
        refs=tuple(dict.fromkeys([*reversed(list(order)),*reversed(node.observation_ids)]))
        by_frame={}
        for oid in refs:
            rec=self.instance_store.observations.get(oid)
            if usable_box(rec):
                by_frame.setdefault(int(rec.frame_id),rec)
        records=list(by_frame.values())[:6]
        label=category(obs.goal_text) or category(node.text)
        visually_checked=[]
        historical_missing="no_usable_registration"
        missing=[]
        for rec in records:
            frame=lookup.get(int(rec.frame_id))
            rgb=read_source(self.client,int(rec.frame_id)) if frame is not None else None
            if rgb is None:
                why="source_pointmap_or_rgb_unavailable"
                missing.append(why)
                self._rv_log(obs,node.iid,"source_depth_rejected",method="registered",reason=why)
                continue
            ref,quality=source_packet(sensor_bridge,frame,rgb,rec.bbox,np.asarray(rec.point)*scale,
                                      scale,self.align_R,revision)
            # An aligned, previously registered metric anchor can guide where
            # to look even if the detector misses a small object in its old view.
            if (ref is not None and quality["reason"]=="measured_registered_surface"
                    and (quality["center_support"] or 0)>=3):
                self._rv_log(obs,node.iid,"source_depth_ready",method="registered",**quality)
                return ref,"ok"
            if not self._reference_visual_match(rec,rgb,label):
                why="source_box_lacks_task_category_support"
                missing.append(why)
                self._rv_log(obs,node.iid,"source_visual_rejected",reason=why,
                             center_support=quality["center_support"],geometry_status=quality["reason"])
                continue
            visually_checked.append(rec)
            self._rv_log(obs,node.iid,"source_depth_ready" if ref else "source_depth_rejected",
                         method="registered",**quality)
            if ref is not None:
                return ref,"ok"
            missing.append(quality["reason"])
            # Keep registration provenance. A sparse 3D point alone may have
            # been resolved on a different surface inside the bounding box.
            ref=self._retry_registered_mask(obs,node,rec,frame,rgb,scale,revision)
            if ref is not None:
                return ref,"ok"
        if missing:
            historical_missing=missing[0]
        try:
            live=self._live_box(obs,node,visually_checked)
        except (OSError,RuntimeError,TimeoutError,EOFError,ValueError,cv2.error) as exc:
            self._rv_log(obs,node.iid,"live_evidence_unavailable",reason=type(exc).__name__)
            live=None
        if live is not None:
            box,rec=live
            fid=packet.get("frame_id")
            frame=lookup.get(fid) if packet.get("source")=="vggt_current_frame" else None
            if frame is not None and usable_box(SimpleNamespace(frame_id=fid,bbox=box)):
                # Require the visual correspondence and agreement with the already mapped point.
                # A successful probe stays local to inspection and never registers a new instance.
                ref,quality=source_packet(sensor_bridge,frame,obs.rgb,box,np.asarray(rec.point)*scale,
                                          scale,self.align_R,revision)
                self._rv_log(obs,node.iid,"source_depth_ready" if ref else "source_depth_rejected",
                             method="matched_live_view",**quality)
                if ref is not None:
                    return ref,"ok"
            self._ev_capture_requested=True
        else:
            self._preserve_live_leads(obs,node)
        return None,historical_missing

    def _retry_registered_mask(self,obs,node,rec,frame,rgb,scale,revision):
        key=(rec.oid,rec.frame_id,revision["num_submaps"],revision["num_loop_closures"],scale)
        if key not in self._ev_mask_depth:
            if len(self._ev_mask_depth)>=16:
                del self._ev_mask_depth[next(iter(self._ev_mask_depth))]
            self._ev_mask_depth[key]=refresh_masked_point(self.client,rec,scale)
        point,why=self._ev_mask_depth[key]
        if point is None:
            self._rv_log(obs,node.iid,"source_depth_rejected",method="registered_mask",reason=why)
            return None
        state=self.client.get_state()
        if any(state.get(k)!=v for k,v in revision.items()):
            self._rv_log(obs,node.iid,"source_depth_rejected",method="registered_mask",reason="map_changed_during_mask_read")
            return None
        ref,quality=source_packet(sensor_bridge,frame,rgb,rec.bbox,point,scale,self.align_R,revision)
        self._rv_log(obs,node.iid,"source_depth_ready" if ref else "source_depth_rejected",
                     method="registered_mask",**quality)
        return ref

    def _turn_toward_box(self,obs,node,packet):
        # The inherited handler also calls this after an already valid JEPA plan fails.
        # Only acquire new evidence when source geometry was explicitly unavailable.
        if not getattr(self,"_ev_source_gap",False):
            return super()._turn_toward_box(obs,node,packet)
        if self._last_motion_failed or self._rv_active is None:
            return None
        step=int(obs.step_count)
        if self._ev_phase is None:
            self._ev_phase=dict(step=step,yaw=0,target=1,issued=0,visited={0})
        state=self._ev_phase
        if state["issued"]>=3:
            return None
        if state["issued"]==0:
            box=packet.get("box")
            if box is not None and (box[0]+box[2])/2>96:
                state["target"]=-1
        if state["yaw"]==state["target"]:
            state["target"]*=-1
        direction=1 if state["target"]>state["yaw"] else -1
        resulting_yaw=state["yaw"]+direction
        state["issued"]+=1
        # Passing through the starting orientation is movement only. Do not force
        # another keyframe there unless the live view independently matches.
        self._ev_capture_requested=resulting_yaw not in state["visited"]
        action=2 if direction>0 else 3
        self._rv_log(obs,node.iid,"recommended_action",stage="instance_evidence_scan",action=action)
        return action

    def _verification_view_action(self,obs,node):
        state=self._ev_phase
        step=int(obs.step_count)
        if state is not None and state["step"]!=step:
            if step!=state["step"]+1 or obs.previous_action not in (2,3):
                # The old heading no longer describes this camera position.
                state["issued"]=3
            else:
                state["yaw"]+=1 if obs.previous_action==2 else -1
                state["visited"].add(state["yaw"])
            state["step"]=step
        self._ev_source_gap=False
        try:
            return super()._verification_view_action(obs,node)
        finally:
            self._ev_source_gap=False

    def _reference_packet(self,obs,node,packet,order):
        try:
            ref,reason=self._probe_reference(obs,node,packet,order)
        except (OSError,RuntimeError,EOFError,TimeoutError,cv2.error) as exc:
            ref,reason=None,"source_backend_"+type(exc).__name__
        self._ev_source_gap=ref is None
        if ref is None:
            self._ev_pending_evidence.add(node.iid)
        return ref,reason

    def _review(self,node,obs):
        if node.iid in self._ev_pending_evidence:
            bound,reason=self._bound_evidence(obs,node)
            if not bound:
                self._rv_log(obs,node.iid,"report_waiting_for_source_evidence",reason=reason)
                self._stamp_pending_outcome("pending:source_recheck","The instance is still missing a checked view. Collect a verified view before reporting it.")
                if self._rv_active and self._rv_active["iid"]!=node.iid:
                    self._rv_active=None
                action=self._inspect(obs,requested=node.iid)
                return action if action is not None else self._resume_exploration(node,obs)
            self._ev_pending_evidence.discard(node.iid)
        return super()._review(node,obs)
