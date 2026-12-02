"""Disambiguate overlapping door observations before handing a new instance to MOST-Nav."""
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"instance_depth_revisit_20261201"))
from evidence_agent import InstanceEvidenceAgent,category,read_source,sensor_bridge
from recovery_agent import camera_patch
from inspection_progress import InspectionProgress
from door_pair import MAX_DOOR_BOX_AREA,changed_view,match_partial,persistent_white_match,region_rgb_agrees
from door_perception import choose,make_candidates,measure
from pair_channel import PairChannel


class DoorEvidenceAgent(InstanceEvidenceAgent):
    geometric_cross_view_identity=True
    max_door_box_area=MAX_DOOR_BOX_AREA
    select_regions=staticmethod(choose)
    refine_regions=staticmethod(make_candidates)
    def _review_init(self):
        super()._review_init()
        self._door=None
        self._door_attempted=set()
        self._door_cooldown=-1
        self._door_busy=False
        self._door_confirmed={}

    def _door_event(self,obs,event,**kwargs):
        self._rv_log(obs,None,event,**kwargs)

    def _select_frame(self,obs,frame,source_step,roi,previous=None):
        rgb=read_source(self.client,frame)
        if rgb is None:
            return None
        meta,overlay=self.client.som_segment(frame)
        selections=self.select_regions(self.vlm,obs,rgb,overlay,meta.get("masks",[]),roi,previous,
                          max_box_area=self.max_door_box_area)
        self._door_event(obs,"door_visual_split",selected=len(selections),
                         by_mask_id=sum(r["mask_id"] is not None for r in selections),
                         color_decisions=[r["white"] for r in selections])
        if not selections:
            return None
        return SimpleNamespace(frame=frame,step=source_step,rgb=rgb,selections=selections,candidates=None)

    def _map_projected_selection(self,obs,frame,view,scale):
        if frame.selections is not None:
            return
        hints=[]
        pose=view["c2w"]
        for i,item in enumerate(frame.earlier_rows):
            point=(item["point"]*scale-pose[:3,3])@pose[:3,:3]
            if point[2]<=.20:
                continue
            uv=(view["K"]@point)[:2]/point[2]*1000./518
            if (uv>12).all() and (uv<988).all():
                hints.append((chr(65+i),float(uv[0]),float(uv[1])))
        roi=frame.roi
        if hints:
            uv=np.array([[x,y] for _,x,y in hints])*.518
            roi=np.clip(np.r_[uv.min(0)-[85,100],uv.max(0)+[85,100]],0,518)
        meta,overlay=self.client.som_segment(frame.frame)
        frame.selections=self.select_regions(self.vlm,obs,frame.rgb,overlay,meta.get("masks",[]),roi,frame.earlier_rgb,hints,
                                max_box_area=self.max_door_box_area,
                                prefer_whole_leaf=getattr(self,"_prefer_whole_leaf",False))
        self._door_event(obs,"door_visual_split",selected=len(frame.selections),
                         by_mask_id=sum(r["mask_id"] is not None for r in frame.selections),
                         color_decisions=[r["white"] for r in frame.selections],map_hints=len(hints))

    def _try_begin(self,obs):
        t=int(obs.step_count)
        recent=[v for v in self._rv_raw.values() if t-v["step"]<=1 and v["frame_id"] not in self._door_attempted]
        if t<self._door_cooldown or not recent:
            return
        lead=max(recent,key=lambda v:(v["step"],v["confidence"]))
        self._door_attempted.add(lead["frame_id"])
        selected=self._select_frame(obs,lead["frame_id"],lead["step"],lead["box"])
        if selected is None:
            self._door_cooldown=t+8
            return
        self._door=SimpleNamespace(first=selected,start=t,last_call=t,attempts=1,plan=None,old=None,pose=None,
                                  seen=set(),memory={},distinct_pair_seen=False)

    def _frame_alignment(self,snapshot,rgb):
        return sensor_bridge.rgb_aligned(snapshot,rgb,6)

    def _metric_frame(self,obs,frame,packet,frames):
        snapshot=frames.get(frame.frame)
        if snapshot is None:
            return None
        # An image's visibility receipt by itself does not prove that it is in the map.
        scale=packet["scale"]
        source=cv2.resize(frame.rgb,(518,518),interpolation=cv2.INTER_AREA)
        aligned=self._frame_alignment(snapshot,source)
        view=sensor_bridge.skew_view(snapshot,scale,stride=6)
        if view is None:
            return None
        pose=view["c2w"]
        x,y,h=self.align_R@(pose[:3,3]/scale)
        direction=self.align_R@pose[:3,2]
        if np.linalg.norm(direction[:2])<.3:
            return None
        self._map_projected_selection(obs,frame,view,scale)
        if frame.candidates is None:
            frame.candidates,reason=self.refine_regions(self.client,frame.frame,frame.selections,
                                                    max_box_area=self.max_door_box_area)
            self._door_event(obs,"door_mask_refinement",masks=len(frame.candidates),reason=reason)
        rows,reason=measure(self.client,frame.candidates,scale)
        if not aligned:
            local=[row for row in rows if region_rgb_agrees(snapshot,source,row["native"]["bbox"])]
            if len(local)!=len(rows) or not local:
                self._door_event(obs,"door_source_rgb_geometry_mismatch",discarded=len(rows)-len(local))
            rows=local
        state=self.client.get_state()
        if any(state.get(k)!=packet["map_revision"].get(k) for k in ("num_submaps","num_loop_closures")):
            return None
        if rows:
            self._door_event(obs,"door_mask_depth",masks=len(rows),spreads_m=[round(r["spread"],3) for r in rows],
                             points=[r["count"] for r in rows],source_step=frame.step,
                             regions=[r["native"]["bbox"] for r in rows],
                             separation_m=round(float(np.linalg.norm(rows[0]["point"]-rows[1]["point"])*scale),3) if len(rows)==2 else None)
        else:
            self._door_event(obs,"door_mask_depth_missing",reason=reason)
        return rows,(float(x),float(y),math.atan2(direction[1],direction[0])),float(h*scale-.19)

    def _later_frame(self,obs,group,packet,rows=()):
        step=int(obs.step_count)
        if group.attempts>=4 or step-group.last_call<(3 if rows else 1):
            return None
        if group.pose is not None and not changed_view(group.pose,packet["map_pose"],packet["scale"]):
            return None
        image=cv2.resize(obs.rgb[...,:3],(518,518),interpolation=cv2.INTER_AREA)
        boxes=sorted(self._control_vision._boxes(image,"door"),key=lambda z:-z[1])
        boxes=[b for b,conf in boxes[:3] if conf>=.37]
        if not boxes and not rows:
            return None
        # Both candidates can appear as separate detector boxes from the second view.
        if boxes:
            a=np.asarray(boxes[:2])
            roi=np.r_[a[:,:2].min(0),a[:,2:].max(0)]
        else:
            roi=np.array([85,85,433,433])
        fid=(packet.get("frame_id") if packet.get("source")=="vggt_current_frame" else None)
        if fid is None:
            fid=self._tool_capture_frame().get("frame_id")
        if fid is None or fid in self._door_attempted:
            return None
        self._door_attempted.add(fid)
        group.attempts+=1
        group.last_call=step
        if rows:
            rgb=read_source(self.client,fid)
            if rgb is None:
                return None
            self.client.flush_map()
            return SimpleNamespace(frame=fid,step=step,rgb=rgb,selections=None,candidates=None,
                                   earlier_rows=rows,earlier_rgb=group.first.rgb,roi=roi)
        return self._select_frame(obs,fid,step,roi,group.first.rgb)

    def _geometry_inputs(self,first,rows,packet,height):
        x,y,h=packet["map_pose"]
        c,s=math.cos(h),math.sin(h)
        scale=packet["scale"]
        crop_image=cv2.resize(first.rgb,(518,518),interpolation=cv2.INTER_AREA)
        anchors=[]
        crops=[]
        boxes=[]
        for row in rows:
            wx,wy,wz=self.align_R@row["point"]
            dx,dy=(wx-x)*scale,(wy-y)*scale
            anchor=[s*dx-c*dy,wz*scale-height,c*dx+s*dy]
            bbox=np.clip(np.asarray(row["native"]["bbox"]),0,518)
            l,t,r,b=bbox.astype(int)
            if b-t<3 or r-l<3:
                continue
            anchors.append(anchor)
            crops.append(crop_image[t:b,l:r])
            boxes.append([(l+r)/1036,(t+b)/1036,(r-l)/518,(b-t)/518,anchor[2]])
        return dict(anchors=anchors,crops=crops,boxes=boxes)

    def _next_view(self,obs,group,packet,source,rows,height):
        step=int(obs.step_count)
        budget=min(5,int(obs.max_steps)-step-1,group.start+27-step)
        if budget<1 or self._last_motion_failed:
            group.plan=None
            return None
        cells=camera_patch(self,packet)
        ref=self._geometry_inputs(source,rows,packet,height)
        if cells is None or not ref["anchors"]:
            return None
        epoch=packet["map_revision"]["num_loop_closures"]
        old=group.plan
        prefix=None if old is None else old.resume(step,obs.previous_action,self._last_motion_failed,
                    packet["map_pose"],packet["scale"],epoch,budget)
        if old is not None and prefix==():
            group.plan=None
            self._door_event(obs,"door_observation_view_reached")
            return None
        if not hasattr(self,"_door_channel"):
            self._door_channel=PairChannel()
        # Record physical pose attempts so a repeat does not restart the same scan.
        x,y,yaw=packet["map_pose"]
        key=(round(x*packet["scale"],1),round(y*packet["scale"],1),round(yaw,1))
        if prefix is None and key in group.seen:
            return None
        group.seen.add(key)
        plan=self._door_channel.infer_pair(dict(packet,cells=cells),ref,dict(step=step,remaining=budget,resume=prefix))
        acts=plan.get("actions",[])
        if not acts or len(acts)>budget or any(a not in (1,2,3) for a in acts):
            group.plan=None
            self._door_event(obs,"door_view_unavailable",reason=plan.get("reason"))
            return None
        group.plan=InspectionProgress.issued(str(obs.episode_id),0,epoch,step,packet["map_pose"],packet["scale"],acts[0],acts[1:])
        self._door_event(obs,"door_jepa_view_action",action=acts[0],reason=plan["reason"],anchors=len(ref["anchors"]),
                         candidate_count=plan.get("candidates"),remaining=len(acts)-1)
        if self.mode=="explore" and self._explore_follower is not None:
            self._explore_follower.dead_reckon(acts[0])
            self._rv_explore_motion=(step,acts[0],self._explore_follower)
        return acts[0]

    def _stage_matched_doors(self,obs,source,rows):
        hits=[r["native"] for r in rows]
        self._register_picked_candidates({"candidates":hits},"white door",None)
        out=self._tool_commit_candidates([dict(candidate_id=r["candidate_id"],verdict="ACCEPT",
                  reason="The mask maps to the same leaf across views and has a positive white-door judgment without a conflicting color judgment.") for r in hits],"white door")
        found=self._door_commit_receipt(obs,source,rows,out)
        # Native review retains ownership of merges, approach, and formal report.
        for record in found:
            if record.get("instance_id") is not None and not record.get("reported"):
                self._door_confirmed[record["instance_id"]]=source.step
        self._door_event(obs,"door_pair_native_commit",registered=len(found),
                         duplicates=len(out.get("duplicate_review",[])),depth_errors=len(out.get("geometry_rejections",[])))
        return bool(found)

    def _door_commit_receipt(self,obs,source,rows,receipt):
        return receipt.get("instances",[])

    def _match_remembered_white(self,obs,group,source,rows,pose,scale):
        group.distinct_pair_seen |= len(rows)==2
        supported=[]
        errors=[]
        if group.distinct_pair_seen and source.frame not in group.memory:
            for old,previous_pose,eligible in group.memory.values():
                if not changed_view(previous_pose,pose,scale):
                    continue
                prior,_=measure(self.client,[r for r in old.candidates if r["native"]["candidate_id"] in eligible],scale)
                matches=persistent_white_match(prior,rows,scale)
                for _,j,error in matches:
                    if all(r["native"]["candidate_id"]!=rows[j]["native"]["candidate_id"] for r in supported):
                        supported.append(rows[j])
                        errors.append(round(error,3))
        if rows:
            group.memory[source.frame]=(source,pose,{r["native"]["candidate_id"] for r in rows})
        if supported:
            self._door_event(obs,"door_cross_view_matched",errors_m=errors,verified_white=len(supported),
                             provisional_white=0,matched=len(supported),method="remembered_separate_views")
        return supported

    def _handoff(self,obs,source,rows):
        self._door=None
        self._door_cooldown=int(obs.step_count)+25
        if self._stage_matched_doors(obs,source,rows):
            return self._choose_high_level_target(obs,"world_state_updated")
        return None

    def _advance(self,obs):
        group=self._door
        step=int(obs.step_count)
        if group is None:
            return None
        if step-group.start>26:
            self._door=None
            self._door_cooldown=step+12
            return None
        stub=SimpleNamespace(iid=0,observation_ids=())
        packet,why=sensor_bridge.project_native(self,obs,stub)
        if packet is None:
            packet=self._relocalize(obs,stub,why)
        if packet is None:
            return None
        revision=packet["map_revision"]
        points=self.client.get_frame_points(stride=6)
        if self.client.last_frame_snapshot_revision!=revision:
            return None
        frames={int(f["frame_id"]):f for f in points}
        primary=self._metric_frame(obs,group.first,packet,frames)
        if primary is None or not primary[0]:
            if primary is not None:
                group.pose=primary[1]
            if group.first.frame not in frames and step-group.start<=2:
                self.client.flush_map()
                return None
            later=self._later_frame(obs,group,packet)
            if later:
                group.first=later
                group.pose=None
            return None
        rows,group.pose,height=primary
        scale=packet["scale"]
        remembered=self._match_remembered_white(obs,group,group.first,rows,group.pose,scale)
        if remembered:
            return self._handoff(obs,group.first,remembered)
        if group.old is None:
            group.old=None if group.attempts>=4 else self._later_frame(obs,group,packet,rows)
        if group.old is not None:
            secondary=self._metric_frame(obs,group.old,packet,frames)
            if secondary is not None:
                other,pose,other_height=secondary
                remembered=self._match_remembered_white(obs,group,group.old,other,pose,scale)
                if remembered:
                    return self._handoff(obs,group.old,remembered)
                matches=match_partial([r["point"] for r in rows],[r["point"] for r in other],packet["scale"])
                if len(rows)==1 and len(other)==2:
                    matches=[(j,i,e) for i,j,e in match_partial([r["point"] for r in other],
                                                                 [r["point"] for r in rows],packet["scale"])]
                if self.geometric_cross_view_identity and matches and changed_view(group.pose,pose,packet["scale"]):
                    supported=[other[j] for i,j,_ in matches if "yes" in (rows[i]["white"],other[j]["white"])
                               and "no" not in (rows[i]["white"],other[j]["white"])]
                    color_confirmed=sum(rows[i]["white"]==other[j]["white"]=="yes" for i,j,_ in matches)
                    self._door_event(obs,"door_cross_view_matched",errors_m=[round(e,3) for _,_,e in matches],
                                     verified_white=color_confirmed,provisional_white=len(supported)-color_confirmed,
                                     matched=len(matches))
                    if supported:
                        return self._handoff(obs,group.old,supported)
                if len(other)>len(rows):
                    group.first=group.old
                    group.pose=pose
                    rows,height=other,other_height
                group.old=None
            elif step-group.old.step>4:
                group.old=None
        return self._next_view(obs,group,packet,group.first,rows,height)

    def _inspect(self,obs,requested=None):
        if self._door_busy or category(obs.goal_text)!="door" or not re.search(r"\bwhite\b",obs.goal_text,re.I):
            return super()._inspect(obs,requested=requested)
        self._door_busy=True
        try:
            action=self._advance(obs)
            if action is not None:
                return action
            action=super()._inspect(obs,requested=requested)
            if requested is None and self._door is None:
                self._try_begin(obs)
            return action
        except (OSError,TimeoutError,EOFError,RuntimeError,cv2.error) as exc:
            self._door_event(obs,"door_backend_error",reason=type(exc).__name__)
            self._door=None
            self._door_cooldown=int(obs.step_count)+8
            return super()._inspect(obs,requested=requested)
        finally:
            self._door_busy=False

    def _build_decider_input(self,obs,local_map=False):
        state,image=super()._build_decider_input(obs,local_map=local_map)
        relevant=[r["id"] for r in state.get("instances",[]) if r["id"] in self._door_confirmed]
        if relevant:
            state=dict(state,door_cross_view_evidence={"matched_instances":relevant,"instruction":
                       "The mapped masks identify the same leaf across views. At least one confirmed it looks white. Approach and verify this exact leaf and its color in the live view before REPORT_FOUND."})
        return state,image

    def _report_visual_bound(self,obs,node):
        return self._bound_evidence(obs,node)

    def _report_found(self,instance_id):
        if instance_id in self._door_confirmed:
            node=self.instance_store.get(instance_id)
            obs=self._last_observation
            if node is not None:
                self._refresh_cues(obs)
                distance=self._instance_distance_m(node)
                bound,why=self._report_visual_bound(obs,node)
                if not bound or distance is None or distance>self.report_near_dist_m:
                    self._door_event(obs,"door_report_pending",reason=why if not bound else "outside_native_report_radius")
                    self._stamp_pending_outcome("pending:door_inspection","Revisit the verified white door at a closer, clear viewing pose.")
                    action=self._inspect(obs,requested=node.iid)
                    return action if action is not None else 2
                self._door_event(obs,"door_live_report_gate_passed",distance_m=round(distance,3))
        return super()._report_found(instance_id)
