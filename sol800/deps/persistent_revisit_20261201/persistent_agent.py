"""Fixed-budget MOST-Nav with persistent evidence-directed inspection."""
import atexit
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"claim_fixed_budget_20261201"))
from fixed_budget import FixedBudgetJepaAgent
from view_agent import ViewChannel, camera_patch, sensor_bridge
from visual_gate import overlap, projected_box
from identity_evidence import category


@dataclass
class Cue:
    observation_ids: tuple
    first_step: int
    visited: int = 0
    next_try: int = 0


def usable_box(record):
    if record is None or record.frame_id is None or record.bbox is None:
        return False
    b=np.asarray(record.bbox,float)
    return (b.shape==(4,) and np.isfinite(b).all() and b.min()>=0 and b.max()<=518
            and np.min(b[2:]-b[:2])>=12 and np.prod(b[2:]-b[:2])<=.60*518**2)


class InspectionChannel(ViewChannel):
    def __init__(self):
        self.temp=tempfile.TemporaryDirectory(prefix="persistent_view_")
        self.path=Path(self.temp.name)/"packet.npz"
        interpreter=os.environ.get("MOST_POLICY_PYTHON",ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python")
        env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME"):
            env.pop(key,None)
        self.proc=subprocess.Popen([str(interpreter),"-u",str(HERE/"view_worker.py")],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        self.buffer=b""
        atexit.register(self.close)
        self.read("LIVE_READY",180)


class PersistentRevisitAgent(FixedBudgetJepaAgent):
    """Use existing registered hypotheses for inspection. The upper model emits reports."""
    review_radius_m=1.35
    review_leg_steps=6
    per_cue_visits=2

    def _review_init(self):
        super()._review_init()
        self._rv_cues={}
        self._rv_active=None
        self._rv_attempt=0
        self._rv_last_step=None
        self._rv_used=deque()
        self._rv_bound={}
        self._rv_current=None
        self._rv_pitch=0
        self._rv_pitch_step=None
        self._rv_sources={}
        self._rv_vlm_hint=None
        self._rv_last_return=-45
        self._rv_view_context=False
        self._rv_explore_motion=None
        self._rv_raw={}
        self._rv_last_raw_frame=None
        self._rv_raw_pending=None

    def _rv_log(self,obs,iid,event,**details):
        if not getattr(self,"output_dir",None):
            return
        row=dict(step=int(obs.step_count),iid=iid,event=event,**details)
        with (Path(self.output_dir)/"persistent_revisit.jsonl").open("a") as stream:
            stream.write(json.dumps(row)+"\n")

    def _feed_frame(self,obs):
        result=super()._feed_frame(obs)
        t=int(obs.step_count)
        if self._rv_pitch_step!=t:
            prev=getattr(obs,"previous_action",None)
            if prev in (4,5):
                self._rv_pitch+=30 if prev==4 else -30
            self._rv_pitch_step=t
        self._remember_unregistered(obs)
        return result

    def _remember_unregistered(self,obs):
        """Keep a visual lead even when the native memory has not registered an instance."""
        t=int(obs.step_count)
        info=self._last_feed_info or {}
        fid=info.get("frame_id")
        label=category(obs.goal_text)
        if (not label or not info.get("is_keyframe") or fid is None
                or fid==self._rv_last_raw_frame or (t>=16 and t%6)):
            return
        self._rv_last_raw_frame=fid
        try:
            image=cv2.resize(np.asarray(obs.rgb)[...,:3],(518,518),interpolation=cv2.INTER_AREA)
            boxes=self._control_vision._boxes(image,label)
        except (OSError,RuntimeError,TimeoutError,EOFError,ValueError,cv2.error) as exc:
            self._rv_log(obs,None,"unregistered_detector_unavailable",reason=type(exc).__name__)
            return
        self._rv_current=(t,label,image,boxes)
        for index,(box,confidence) in enumerate(sorted(boxes,key=lambda x:-x[1])[:2]):
            if confidence<.52 or not usable_box(SimpleNamespace(frame_id=fid,bbox=box)):
                continue
            item=dict(frame_id=int(fid),step=t,box=tuple(float(v) for v in box),confidence=round(confidence,4))
            self._rv_raw[(fid,index)]=item
            if len(self._rv_raw)>8:
                del self._rv_raw[next(iter(self._rv_raw))]
            self._rv_log(obs,None,"unregistered_visual_cue",confidence=round(confidence,3))

    def _refresh_cues(self,obs):
        t=int(obs.step_count)
        for iid in list(self._rv_cues):
            node=self.instance_store.get(iid)
            if node is None or node.reported:
                del self._rv_cues[iid]
        for node in self.instance_store.available():
            records=[self.instance_store.observations.get(oid) for oid in node.observation_ids]
            records=[r for r in records if usable_box(r) and r.step<=t]
            if not records:
                continue
            # Prefer intact, moderately sized source boxes. Keep at most one per camera frame.
            def quality(r):
                b=np.asarray(r.bbox)
                inside=float(np.min(np.r_[b[:2],518-b[2:]]))
                return (min(inside,20),min(float(np.prod(b[2:]-b[:2])),.12*518**2),r.step)
            by_frame={}
            for record in sorted(records,key=quality,reverse=True):
                by_frame.setdefault(record.frame_id,record.oid)
            sources=tuple(list(by_frame.values())[:3])
            cue=self._rv_cues.get(node.iid)
            if cue is None:
                self._rv_cues[node.iid]=Cue(sources,min(r.step for r in records))
                self._rv_log(obs,node.iid,"remembered",sources=len(sources))
            elif cue.observation_ids!=sources:
                cue.observation_ids=sources
                self._rv_log(obs,node.iid,"evidence_updated",sources=len(sources))
        used=self.instance_store.observations.values()
        for key,item in list(self._rv_raw.items()):
            if t-item["step"]>96 or any(r.frame_id==item["frame_id"] and usable_box(r)
                                      and overlap(np.asarray(r.bbox),np.asarray(item["box"]))>=.35 for r in used):
                del self._rv_raw[key]

    def _build_decider_input(self,obs,local_map=False):
        state,image=super()._build_decider_input(obs,local_map)
        self._refresh_cues(obs)
        known={x["id"] for x in state.get("instances",[])}
        t=int(obs.step_count)
        pending=[dict(instance_id=i,first_seen_step=c.first_step,source_views=len(c.observation_ids))
                 for i,c in self._rv_cues.items() if i in known and not self._rv_bound.get((t,i))]
        proposals=sorted(self._rv_raw.values(),key=lambda r:(r["confidence"],r["step"]),reverse=True)[:4]
        if pending or proposals or self._rv_vlm_hint is not None:
            state=dict(state,revisit_evidence={
                "pending":pending[:6],"current_confirmed_instance":self._rv_vlm_hint,
                "unregistered_frames":[dict(frame_id=r["frame_id"],observed_step=r["step"],
                    predicted_box=list(r["box"])) for r in proposals],
                "instruction":"Pending cues are not new finds. Consider returning to a promising prior view. "
                "Unregistered frame leads can be inspected with the normal view-frame tool and registered "
                "only after confirming the full task description. "
                "If the live view supports the same instance, inspect its attributes before reporting. "
                "When local evidence is exhausted, continue via a reachable unexplored opening or frontier."})
        return state,image

    def _decider_next(self,obs,event,images=None,state_fn=None):
        node=self.instance_store.get(self.target_instance_id) if event=="arrival" else None
        if node is None or node.reported:
            return super()._decider_next(obs,event,images,state_fn)
        self._refresh_cues(obs)
        bound,reason=self._bound_evidence(obs,node)
        original=state_fn or (lambda:self._build_decider_input(obs))
        def with_evidence():
            state,image=original()
            if self.target_instance_id!=node.iid or node.reported:
                return state,image
            check=dict(instance_id=node.iid,status="bound" if bound else "unresolved",reason=reason,
                       instruction="Verify the exact task description. If unresolved, prefer a new view "
                                   "when useful. Lack of a visual match alone is inconclusive.")
            return dict(state,current_instance_evidence=check),image
        return super()._decider_next(obs,event,images,with_evidence)

    def _source(self,record):
        if record.oid not in self._rv_sources:
            meta,raw=self.client.get_frame_image(record.frame_id)
            if not meta.get("found") or not raw:
                return None
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            self._rv_sources[record.oid]=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(518,518))
            if len(self._rv_sources)>12:
                del self._rv_sources[next(iter(self._rv_sources))]
        return self._rv_sources[record.oid]

    def _bound_evidence(self,obs,node):
        t=int(obs.step_count)
        key=(t,node.iid)
        if key in self._rv_bound:
            return self._rv_bound[key]
        self._rv_bound={k:v for k,v in self._rv_bound.items() if k[0]==t}
        cue=self._rv_cues.get(node.iid)
        goal_label=category(obs.goal_text)
        label=goal_label or category(node.text)
        if cue is None or not label or getattr(obs,"rgb",None) is None:
            return False,"no_supported_source_or_category"
        if goal_label and category(node.text) not in (None,goal_label):
            return False,"registered_category_conflicts_with_goal"
        reason="no_current_region_bound_to_source"
        try:
            if self._rv_current is None or self._rv_current[:2]!=(t,label):
                image=cv2.resize(np.asarray(obs.rgb)[...,:3],(518,518),interpolation=cv2.INTER_AREA)
                boxes=self._control_vision._boxes(image,label)
                self._rv_current=t,label,image,boxes
            _,_,image,boxes=self._rv_current
            for oid in cue.observation_ids:
                rec=self.instance_store.observations.get(oid)
                if rec is None:
                    continue
                box=np.asarray(rec.bbox,float)
                src=self._source(rec)
                if src is None:
                    continue
                a=src[::8,::8].astype(float)
                frame=self._last_feed_info.get("frame_id")
                same=(rec.frame_id==frame and float(np.abs(a-image[::8,::8]).mean())<=3)
                projected=box if same else projected_box(src,box,image)
                if projected is None:
                    continue
                if not any(conf>=.40 and overlap(projected,b)>=.35 for b,conf in boxes):
                    continue
                source_boxes=boxes if same else self._control_vision._boxes(src,label)
                if any(conf>=.40 and overlap(box,b)>=.35 for b,conf in source_boxes):
                    self._rv_bound[key]=(True,"live_region_matches_registered_region")
                    return self._rv_bound[key]
        except (OSError,RuntimeError,TimeoutError,EOFError,ValueError,cv2.error) as exc:
            reason="visual_backend_"+type(exc).__name__
        self._rv_bound[key]=(False,reason)
        return self._rv_bound[key]

    def _verification_view_action(self,obs,node):
        packet,reason=sensor_bridge.project_native(self,obs,node)
        if packet is None:
            self._rv_log(obs,node.iid,"blocked",stage="current_pose",reason=reason)
            return None
        cue=self._rv_cues.get(node.iid)
        order=([i for i in node.observation_ids if i not in cue.observation_ids]
               +list(reversed(cue.observation_ids)) if cue else node.observation_ids)
        ref,reason=sensor_bridge.project_registered(self,obs,SimpleNamespace(observation_ids=order))
        if ref is None or ref["map_revision"]!=packet["map_revision"]:
            self._rv_log(obs,node.iid,"blocked",stage="registered_source",
                         reason=reason if ref is None else "map_revision_mismatch")
            return self._turn_toward_box(obs,node,packet)
        epoch=packet["map_revision"].get("num_loop_closures")
        cells=camera_patch(self,packet)
        if cells is None or epoch is None:
            self._rv_log(obs,node.iid,"blocked",stage="clearance_map",reason="missing_grid_or_epoch")
            return self._turn_toward_box(obs,node,packet)
        # The reconstructed camera is nominally level. Recover a salient vertical angle
        # with one native tilt action when the same localized box supports it.
        box=packet.get("box")
        if (self._rv_view_context and self._rv_active and box is not None
                and not self._rv_active["tilted"] and abs(self._rv_pitch)<=30):
            left,top,right,bottom=box
            if 60 <= (left+right)/2 <=132:
                desired=30 if (top+bottom)/2<34 else -30 if (top+bottom)/2>158 else 0
                if desired!=self._rv_pitch and abs(desired-self._rv_pitch)==30:
                    self._rv_active["tilted"]=True
                    action=4 if desired>self._rv_pitch else 5
                    self._rv_log(obs,node.iid,"recommended_action",stage="pitch_geometry",action=action)
                    return action
        if getattr(self,"_rv_channel",None) is None:
            self._rv_channel=InspectionChannel()
        source=dict(packet,cells=cells,ref_pose=ref["map_pose"],ref_scale=ref["scale"],
                    ref_anchor_xyz=ref.get("anchor_xyz"),ref_rgb=ref["rgb"],ref_depth=ref["depth"])
        used=self._rv_active["actions"] if self._rv_active else self._rr_pending.get(node.iid,{}).get("actions",0)
        reply=self._rv_channel.infer(source,dict(
            step=int(obs.step_count),epoch=epoch,previous=getattr(obs,"previous_action",None),
            bump=bool(self._last_motion_failed and obs.previous_action==1),
            remaining=min(self.review_leg_steps-used,int(obs.max_steps)-int(obs.step_count)-1),
            token=[str(obs.episode_id),str(node.iid),self._rv_attempt],ref_box=list(map(int,ref["box"])),
            recover=bool(self._rv_active and self._rv_active["recover"])))
        action=reply.get("action")
        if action not in (None,1,2,3):
            raise ValueError("unexpected horizontal JEPA action")
        self._rv_log(obs,node.iid,"recommended_action" if action else "blocked",
                     stage="route_worker",reason=reply["reason"],action=action)
        if action is None and reply["reason"]=="no_admitted_observation_pose":
            return self._turn_toward_box(obs,node,packet)
        if (action is None and self._rv_view_context and self._rv_active
                and used+1<self.review_leg_steps and not self._rv_active["recover"]
                and reply["reason"] in ("no_safe_next_step","pose_or_feedback_changed")):
            self._rv_active["recover"]=True
            self._rv_attempt+=1
            return self._verification_view_action(obs,node)
        return action

    def _turn_toward_box(self,obs,node,packet):
        box=packet.get("box")
        if box is None or self._rv_active is None or self._rv_active["actions"]:
            return None
        x=(box[0]+box[2])/2
        if 60<=x<=132:
            return None
        action=2 if x<60 else 3
        self._rv_log(obs,node.iid,"recommended_action",stage="bearing_only",action=action)
        return action

    def _start_inspection(self,obs,iid):
        cue=self._rv_cues.get(iid)
        t=int(obs.step_count)
        if cue is None or cue.visited>=self.per_cue_visits or t<cue.next_try or len(self._rv_used)>=10:
            return False
        self._rv_attempt+=1
        cue.visited+=1
        self._rv_active=dict(iid=iid,actions=0,tilted=False,recover=False)
        self._rv_log(obs,iid,"inspection_started")
        return True

    def _inspect(self,obs,requested=None):
        t=int(obs.step_count)
        if self._rv_last_step==t and (requested is None or (self._rv_used and self._rv_used[-1]==t)):
            return None
        self._rv_last_step=t
        while self._rv_used and self._rv_used[0]<t-44:
            self._rv_used.popleft()
        self._refresh_cues(obs)
        if self._rv_active is None:
            if requested is None:
                if getattr(self,"_opening_active",None) is not None:
                    return None
                if self.mode=="nav":
                    options=[self.target_instance_id]
                else:
                    options=list(self._rv_cues)
                nearby=[]
                for i in options:
                    if i not in self._rv_cues:
                        continue
                    d=self._instance_distance_m(self.instance_store.get(i))
                    if d is not None and d<=self.review_radius_m:
                        nearby.append((d,i))
                requested=min(nearby,default=(None,None))[1]
            if requested is None or not self._start_inspection(obs,requested):
                return None
        phase=self._rv_active
        iid=phase["iid"]
        node=self.instance_store.get(iid)
        if node is None or node.reported:
            self._rv_active=None
            return None
        bound,reason=self._bound_evidence(obs,node)
        if bound and requested is None:
            d=self._instance_distance_m(node)
            if d is not None and d<=self.report_near_dist_m:
                self._rv_active=None
                self._rv_cues[iid].next_try=t+18
                self._rv_log(obs,iid,"confirmed_after_inspection",reason=reason)
                self._rv_vlm_hint=iid
                try:
                    return self._choose_high_level_target(obs,"world_state_updated")
                finally:
                    self._rv_vlm_hint=None
        if (phase["actions"]<self.review_leg_steps and len(self._rv_used)<10
                and t+1<int(obs.max_steps)):
            self._rv_view_context=True
            try:
                action=self._verification_view_action(obs,node)
            finally:
                self._rv_view_context=False
            if action in (1,2,3,4,5):
                self._rv_used.append(t)
                phase["actions"]+=1
                follower=getattr(self,"_explore_follower",None)
                if action in (1,2,3) and self.mode=="explore" and follower is not None:
                    follower.dead_reckon(action)
                    self._rv_explore_motion=(t,action,follower)
                return action
        if phase["actions"] and self._last_motion_failed:
            self._rv_log(obs,iid,"movement_contact")
        self._rv_log(obs,iid,"inspection_deferred",reason=reason)
        self._rv_active=None
        self._rv_cues[iid].next_try=t+18
        return None

    def _nav_action(self,obs):
        if self._last_motion_failed:
            if self._rv_active is not None:
                self._rv_attempt+=1
                self._rv_active["recover"]=True
                self._rv_log(obs,self._rv_active["iid"],"native_collision_recovery")
            return super()._nav_action(obs)
        action=self._inspect(obs)
        return (action,False,False) if action is not None else super()._nav_action(obs)

    def _explore_action(self,obs):
        prior=self._rv_explore_motion
        if prior and prior[0]<int(obs.step_count):
            self._rv_explore_motion=None
            if (prior[0]+1==int(obs.step_count) and prior[1]==1 and self._last_motion_failed
                    and prior[2] is self._explore_follower):
                prior[2].undo_dead_reckon(1)
                if self._rv_active is not None:
                    self._rv_attempt+=1
                    self._rv_active["recover"]=True
        action=None if self._last_motion_failed else self._inspect(obs)
        if action is None and not self._last_motion_failed:
            action=self._return_to_view(obs)
        return action if action is not None else super()._explore_action(obs)

    def _return_to_view(self,obs):
        """Give a mapped prior observation one bounded chance to re-enter exploration."""
        t=int(obs.step_count)
        if (getattr(self,"_explore_follower",None) is not None or t-self._rv_last_return<45
                or int(obs.max_steps)-t<24 or not self._rv_cues):
            return None
        self._rv_last_return=t
        scale=self._metric_scale_value()
        pos=self._current_aligned_xy()
        if not scale or pos is None:
            return None
        candidates=[]
        for iid,cue in self._rv_cues.items():
            node=self.instance_store.get(iid)
            d=self._instance_distance_m(node)
            if t>=cue.next_try and cue.visited<self.per_cue_visits and d is not None and 1.35<d<=4.:
                candidates.append((d,cue.first_step,iid))
        for _,_,iid in sorted(candidates)[:2]:
            cue=self._rv_cues[iid]
            node=self.instance_store.get(iid)
            label=category(node.text) or category(obs.goal_text)
            rec=self.instance_store.observations.get(cue.observation_ids[0])
            if not label or not usable_box(rec):
                continue
            box=np.asarray(rec.bbox,float)
            try:
                match=self._control_vision._source(self,(rec.frame_id,tuple(box),label),rec.frame_id,box,label)
            except (OSError,RuntimeError,TimeoutError,EOFError,ValueError,cv2.error) as exc:
                self._rv_log(obs,iid,"return_unavailable",reason="source_backend_"+type(exc).__name__)
                return None
            if match is None or match[1]["matched"]<.45:
                continue
            ref,why=sensor_bridge.project_registered(self,obs,SimpleNamespace(observation_ids=[rec.oid]))
            grid=self._frontier_grid
            if ref is None or grid is None:
                self._rv_log(obs,iid,"return_unavailable",reason=why if ref is None else "no_grid")
                continue
            scale=ref["scale"]
            pos=self._current_aligned_xy()
            goal=np.asarray(ref["map_pose"][:2])
            if pos is None:
                continue
            path=grid.astar(np.asarray(pos),goal,snap_radius=1)
            if path is None or len(path)<2:
                continue
            route=np.asarray(path)
            cost=float(scale*np.linalg.norm(np.diff(route,axis=0),axis=1).sum())
            if not .5<=cost<=3. or np.linalg.norm(route[-1]-goal)*scale>.25:
                continue
            cluster=dict(path=grid.shortcut(list(path)),world=goal,scale=scale,
                         key=("remembered_instance_view",iid,t),reason="remembered_instance_view",
                         path_cost_m=cost)
            if self._activate_frontier(obs,cluster,"persistent instance evidence"):
                self._rv_log(obs,iid,"return_to_known_view",path_m=round(cost,2))
                return self._explore_follow(obs)
        return None

    def _review(self,node,obs):
        self._refresh_cues(obs)
        bound,reason=self._bound_evidence(obs,node)
        # Absence of a cross-view match is inconclusive. A strong hold requires
        # the two independent visual checks already maintained by the parent.
        contradiction=False
        if not bound:
            try:
                hint,_=self._arrival_hint(obs,node)
                contradiction=bool(hint)
            except (OSError,RuntimeError,ValueError,TimeoutError,EOFError) as exc:
                self._rv_log(obs,node.iid,"source_review_unavailable",reason=type(exc).__name__)
        self._rv_log(obs,node.iid,"report_evidence",bound=bound,reason=reason,contradiction=contradiction)
        if not contradiction:
            action=super()._review(node,obs)
            if action==6:
                self._rv_active=None
                self._rv_cues.pop(node.iid,None)
            return action
        self._stamp_pending_outcome("pending:source_recheck","Independent visual checks contradict this claim. Revisit the candidate before reissuing.")
        if self._rv_active and self._rv_active["iid"]!=node.iid:
            self._rv_active=None
        action=self._inspect(obs,requested=node.iid)
        if action is not None:
            return action
        return self._resume_exploration(node,obs)
