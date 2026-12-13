"""Route a source-bound, unconfirmed SAM region through the ordinary relook path."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

STAGE = Path(__file__).resolve().parent
MAX_RELOOK_ACTIONS = 22
SUSPENDED_ROUTE = (
    "_active_branch_key", "_explore_recovery_queue", "_explore_recovery_stage",
    "_nav_recovery_queue", "_nav_recovery_stage", "_nav_collision_streak",
)
REQUEST = (
    "\nKeep the ordinary selected list for regions you can already identify. Also return "
    "up to two relook items for DIFFERENT regions that plausibly show parts of requested "
    "object, but is too cropped, occluded or unclear to select. An attached numbered SAM "
    "mask can be useful even when its contents cannot yet be confirmed. Review the whole "
    "image independently of any earlier direction hint. Do not nominate unrelated surfaces, "
    "mere light or random objects. Use a pixel on the plausible item inside its numbered "
    "region. If you see a specific plausible object and no numbered mask delineates it, "
    "give mask_id=null and a tight box around the visible part. Use 0-1000 coordinates "
    "in the original full image. Add "
    '"relook":[{"mask_id":integer or null,"xy":[x,y],"box":[x0,y0,x1,y1] or null,"reason":"cropped|occluded|unclear",'
    '"cue":"specific visible object part"}] to the same JSON object, or "relook":[] '
    "if there is no positive clue. Relook requests never count as selections."
)


def cue_box(box):
    if (isinstance(box,list) and len(box)==4
            and all(type(v) in (int,float) and 0<=v<=1000 for v in box)
            and box[0]+3<box[2] and box[1]+3<box[3]):
        return [v/1000 for v in box]
    return None


def observation_key(job):
    frame = job.get('frame',job.get('fid'))
    mask = job.get('mask_id',job.get('mid',job.get('cid')))
    return (frame,mask) if mask is not None else (frame,tuple(job.get('box') or ()))


def relook_hint(value, selected):
    if not isinstance(value,dict) or "mask_id" not in value:
        return None
    mid = value["mask_id"]
    if mid is not None and type(mid) is not int:
        return None
    xy=value.get("xy")
    box = cue_box(value.get('box'))
    if mid is None and box is not None:
        xy = [500*(box[0]+box[2]),500*(box[1]+box[3])]
    if (mid in selected or (mid is None and box is None)
            or value.get("reason") not in ("cropped","occluded","unclear")
            or not isinstance(value.get("cue"),str) or not value["cue"].strip()
            or not isinstance(xy,list) or len(xy)!=2
            or not all(type(x) in (int,float) and 0<=x<1000 for x in xy)):
        return None
    return dict(mask_id=mid,xy=xy,box=box,reason=value["reason"],cue=value["cue"][:180])


class UnselectedRelook:
    def _hint_pool(self):
        if getattr(self,"_hint_owner",None) is not self._proposal_queue:
            self._hint_owner=self._proposal_queue
            self._hint_jobs={}
            self._hint_planning=None
            self._hint_returns=0
            self._patch_reviews=0
            self._patch_review_step=-100
        return self._hint_jobs

    def _review_unselected_patches(self,obs,job,selected,images):
        step=int(obs.step_count)
        if self._patch_reviews>=5 or step-self._patch_review_step<3:
            return None
        fid=job["fid"]
        parts=dict(images)
        rgb,overlay=parts.get("source_frame"),parts.get(f"som_{fid}")
        if not rgb or not overlay:
            return None
        header,repeat=self.client.som_segment(fid)
        if repeat!=overlay or header.get("frame_id")!=fid:
            return None
        raw=cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR)
        if raw is None:
            return None
        h,w=raw.shape[:2]
        rows=[]
        for item in header.get("masks",[]):
            mid=item["mask_id"]
            if mid in selected or not .003<=item["area_frac"]<=.10:
                continue
            bounds=np.asarray(item["bbox"])*np.tile([w,h],2)/1000.
            l,t,r,b=np.rint(bounds).astype(int)
            if min(r-l,b-t)<12:
                continue
            pad=max(6,int(.18*max(r-l,b-t)))
            crop=raw[max(t-pad,0):min(b+pad,h),max(l-pad,0):min(r+pad,w)]
            if not crop.size:
                continue
            rows.append((mid,item["centroid"],crop))
        if not rows:
            return None
        rows=rows[:20]
        canvas=np.full((160*((len(rows)+3)//4),640,3),247,np.uint8)
        for i,(mid,_,crop) in enumerate(rows):
            x,y=(i%4)*160,(i//4)*160
            ratio=min(150/crop.shape[1],135/crop.shape[0])
            image=cv2.resize(crop,(max(1,round(crop.shape[1]*ratio)),max(1,round(crop.shape[0]*ratio))))
            canvas[y+20:y+20+image.shape[0],x:x+image.shape[1]]=image
            cv2.putText(canvas,str(mid),(x+3,y+16),cv2.FONT_HERSHEY_SIMPLEX,.53,(12,12,12),2)
        encoded,data=cv2.imencode(".jpg",canvas,[cv2.IMWRITE_JPEG_QUALITY,92])
        if not encoded:
            return None
        self._patch_reviews+=1
        self._patch_review_step=step
        prompt=(f"Task: {job['goal']}. The inputs are the full original image, its numbered SAM "
                "overlay, and a contact sheet of still-unselected SAM regions, cropped from the uncolored "
                "original. The crop includes its context. Examine every crop, including objects partly "
                "seen through openings or at the image edge. Propose at most one region that plausibly "
                "contains a requested object or a recognizable physical part of one, and that merits a "
                "closer or less occluded view. Ignore merely similar-looking surfaces and the object "
                "already picked elsewhere in the source. Never use a nearby object that is outside "
                "the numbered region. The proposal is for camera reobservation only. "
                "Return JSON {'mask_id': integer or null, 'reason':'occluded|cropped|unclear', "
                "'cue':'why this could be a distinct task object'}. Use null without a visual clue.")
        result=super()._chat(obs,job,"unselected_patch_review",prompt,
            [("source_frame",rgb),(f"som_{fid}",overlay),("unselected_original_rgb_crops",data.tobytes())])
        if not isinstance(result,dict):
            return None
        xy=next((xy for mid,xy,_ in rows if mid==result.get("mask_id")),None)
        return relook_hint(dict(result,xy=xy),selected)

    def _chat(self,obs,job,kind,prompt,images):
        if kind!="native_cue_select":
            return super()._chat(obs,job,kind,prompt,images)
        hints=self._hint_pool()
        fid=job["fid"]
        # Text-goal candidates have no image-goal or quota-index ambiguity.
        enabled=(getattr(obs,"goal_type",None)!="image" and not self._goal_images_payload()
                 and not job.get("retained_return"))
        if enabled:
            prompt+=REQUEST
        out=super()._chat(obs,job,kind,prompt,images)
        if not enabled or not isinstance(out,dict):
            return out
        attempted=out.get("relook")
        confirmed=out.get("selected")
        if not isinstance(confirmed,list):
            return out
        selected={r["mask_id"] for r in confirmed if isinstance(r,dict) and type(r.get("mask_id")) is int}
        nominations=[]
        for item in attempted[:2] if isinstance(attempted,list) else []:
            hint=relook_hint(item,selected)
            if hint is not None:
                nominations.append(hint)
        if not nominations and not any(key[0]==fid for key in hints):
            fallback=self._review_unselected_patches(obs,job,selected,images)
            if fallback is not None:
                nominations.append(fallback)
        parts=dict(images)
        rgb,overlay=parts.get("source_frame"),parts.get(f"som_{fid}")
        if rgb:
            for hint in nominations:
                if overlay or hint['mask_id'] is None:
                    self._store_relook_hint(obs,job,hint,rgb,overlay)
        return out

    def _store_relook_hint(self,obs,job,hint,rgb,overlay=None):
        fid = job['fid']
        image_only = hint['mask_id'] is None
        if not image_only and not hint.get('box'):
            meta,current=self.client.som_segment(fid)
            if current==overlay and meta.get('frame_id')==fid:
                region=next((r for r in meta.get('masks',[]) if r['mask_id']==hint['mask_id']),{})
                hint['box']=cue_box(list(region.get('bbox') or []))
        key = observation_key(dict(hint,frame=fid))
        if key in self._hint_pool():
            return
        self._hint_pool()[key]=dict(hint,frame=fid,orig=rgb,raw_hash=sha256(rgb).hexdigest(),
            overlay_hash=sha256(overlay).hexdigest() if overlay else None,
            step=int(job['step']),status='waiting' if image_only else 'unmapped',
            intake='sol_without_sam' if image_only else 'sam_not_selected')
        self._route_log(obs,'unselected_relook_hint',frame=fid,**hint)

    def _note(self,obs,event,job,**details):
        super()._note(obs,event,job,**details)
        if event=='cue_evidence' and details.get('verdict')=='UNCERTAIN' and details.get('cid'):
            self._remember_revisit(obs,details['cid'])
            return
        if (event!='cue_discard' or details.get('reason')!='no_native_masks'
                or not job.get('rgb') or any(key[0]==job['fid'] for key in self._hint_pool())):
            return
        prompt=(f"Task: {job['goal']}. SAM provided no usable regions. In the original RGB, "
                "nominate only a visible physical cue that plausibly belongs to a requested object. "
                "Return JSON {\"box\":[x0,y0,x1,y1],\"cue\":\"visible physical part\","
                "\"reason\":\"cropped|occluded|unclear\"}. Box coordinates are 0-1000. "
                "Return {\"box\":null} if there is no concrete cue. This is a revisit nomination.")
        answer=self._chat(obs,job,'no_sam_relook_cue',prompt,
                          [('source_frame',job['rgb']),*self._goal_images_payload()])
        hint=relook_hint(dict(answer,mask_id=None),set()) if isinstance(answer,dict) else None
        if hint is not None:
            self._store_relook_hint(obs,job,hint,job['rgb'])

    def _process_queued_picks(self):
        answer=super()._process_queued_picks()
        obs=self._last_observation
        if obs is None:
            return answer
        hints=self._hint_pool()
        old=[x for x in hints.values() if x["status"]=="unmapped" and x['mask_id'] is not None]
        for job in old:
            fid=job["frame"]
            if self.client.get_frame_pose(fid) is None:
                continue
            meta,overlay=self.client.som_segment(fid)
            if (not overlay or sha256(overlay).hexdigest()!=job["overlay_hash"]
                    or meta.get("frame_id")!=fid):
                job["status"]="invalid_source"
                continue
            from surface_mapper import unpack
            pick=self.client.pick_segment(fid,[job["mask_id"]])
            mask=next((unpack(p) for p in pick.get("candidates",[])
                       if p.get("frame_id")==fid and p.get("mask_id")==job["mask_id"]),None)
            if mask is None:
                continue
            x,y=(int(t*518/1000) for t in job["xy"])
            # The pointer and exact mask must describe the same visible region.
            if mask.shape!=(518,518) or int(mask.sum())<24:
                job["status"]="invalid_mask"
                self._route_log(obs,"unselected_relook_mask_mismatch",frame=fid,mask_id=job["mask_id"])
                continue
            if not mask[y,x]:
                iy,ix=np.nonzero(mask)
                closest=int(np.argmin((ix-x)**2+(iy-y)**2))
                if math.hypot(ix[closest]-x,iy[closest]-y)>24:
                    job["status"]="invalid_mask"
                    self._route_log(obs,"unselected_relook_mask_mismatch",frame=fid,mask_id=job["mask_id"])
                    continue
                job["xy"]=[float(1000*(ix[closest]+.5)/518),float(1000*(iy[closest]+.5)/518)]
            tag=f"relook_{fid}_{job['mask_id']}"
            job.update(cid=tag,mask=mask,identity=None,status="waiting",attempts=0,unselected=True)
            self._memory(obs)[fid,tag]=job
            self._route_log(obs,"unselected_relook_ready",frame=fid,mask_id=job["mask_id"])
            break
        return answer

    def _retain_is_open(self,job):
        if job.get("unselected"):
            return job["status"]=="waiting" and job.get('attempts',0)<2
        return super()._retain_is_open(job)

    def _view_geometry(self,obs,job):
        if not job.get("unselected"):
            return super()._view_geometry(obs,job)
        from consistent_dispatch_agent import _geometry
        view=_geometry._frame_geometry(self,job["frame"],job)
        if view is None:
            return None
        stride=_geometry.STRIDE
        y,x=np.indices(view["grid"].shape[:2])
        region=job["mask"][::stride,::stride]&np.isfinite(view["grid"]).all(axis=-1)
        y,x=y[region]*stride,x[region]*stride
        if len(x)<5:
            return None
        px,py=np.asarray(job["xy"])*.518
        order=np.argsort((x-px)**2+(y-py)**2)[:min(12,len(x))]
        close=view["grid"][y[order]//stride,x[order]//stride]
        anchor=np.median(close,axis=0)
        camera=view["c2w"]
        axial=((anchor-camera[:3,3])@camera[:3,:3])*[1,-1,1]
        if axial[2]<=.05:
            return None
        v,u=np.nonzero(job["mask"])
        box=np.array([u.min(),v.min(),u.max()+1,v.max()+1])
        l,t,r,b=box
        raw=cv2.imdecode(np.frombuffer(job["orig"],np.uint8),cv2.IMREAD_COLOR)
        if raw is None or raw.shape[:2]!=(518,518):
            return None
        crop=cv2.cvtColor(raw[t:b,l:r],cv2.COLOR_BGR2RGB)
        return dict(point=anchor,camera=camera,intrinsics=view["K"],axial=axial,
                    box=box/518.,crop=crop,relook_job=job)

    def _rank_positions(self,geom,scale,distinct_view):
        if "relook_job" not in geom:
            return super()._rank_positions(geom,scale,distinct_view)
        origin=self.align_R@geom["camera"][:3,3]
        target=self.align_R@geom["point"]
        direction=self.align_R@geom["camera"][:3,2]
        old_yaw=math.atan2(direction[1],direction[0])
        relative=target[:2]-origin[:2]
        if np.linalg.norm(relative)<.10/scale:
            return None,[]
        facing=relative/np.linalg.norm(relative)
        side=np.array([-facing[1],facing[0]])
        current=(self.follower.x,self.follower.y)
        offsets=[d*facing+w*side for d in (.35,.75,1.20,1.7,2.25,2.7)
                 for w in (0.,-.35,.35,-.65,.65)]
        customize=getattr(self,"_relook_options",None)
        visibility=customize(geom,scale,distinct_view) if customize is not None else None
        if visibility is not None:
            offsets=visibility[0]
        rows=[]
        cells=set()
        for offset in offsets:
            point=origin[:2]+offset/scale
            cell=self.grid.world_to_cell(point)
            if cell in cells or self.grid.nearest_traversable(cell,0)!=cell:
                continue
            path=self.grid.astar(current,point,snap_radius=2)
            if path is None or not len(path):
                continue
            cells.add(cell)
            if visibility is not None and not self._allow_relook_position(geom,point,origin,scale,visibility):
                continue
            path=self.grid.shortcut(path)
            meters=scale*sum(np.linalg.norm(np.asarray(a)-b) for a,b in zip(path,path[1:]))
            dist=target-np.r_[point,origin[2]]
            horizontal=np.linalg.norm(dist[:2])
            if not .30<=horizontal*scale<=4.0 or meters>3.1:
                continue
            yaw=math.atan2(dist[1],dist[0])
            elevations=np.array([-45.,-15.,15.,45.])
            upward=math.degrees(math.atan2(dist[2],horizontal))
            tilt=float(min(elevations,key=lambda v:abs(v-upward)))
            elevation=math.radians(tilt)
            projected=[0.,math.cos(elevation)*dist[2]-math.sin(elevation)*horizontal,
                       math.sin(elevation)*dist[2]+math.cos(elevation)*horizontal]
            rows.append(dict(xy=point.tolist(),yaw=yaw,relative_yaw=math.remainder(old_yaw-yaw,math.tau),
                projected=(np.asarray(projected)*scale).tolist(),meters=float(meters),path=path,
                height=origin[2],view_offset=float(np.linalg.norm(offset)),tilt=tilt))
        if not rows:
            return None,[]
        with tempfile.TemporaryDirectory(prefix="unselected_view_",dir=STAGE/"trial58") as folder:
            packet=Path(folder)/"view.npz"
            np.savez(packet,source=geom["axial"]*scale,box=geom["box"],crop=geom["crop"],
                     focal=np.diag(geom["intrinsics"])[:2]/518.,
                     views=[r["projected"] for r in rows],yaw=[r["relative_yaw"] for r in rows])
            output=subprocess.check_output([str(STAGE.parent/"mapping_runtime/env/bin/python"),
                "-B",str(STAGE/"view_rank.py"),str(packet)],text=True,timeout=95)
        reply=json.loads(next(s[14:] for s in output.splitlines() if s.startswith("REVISIT_VIEWS ")))
        for row,score,box in zip(rows,reply["scores"],reply["boxes"]):
            row.update(score=score,box=box)
        valid=[row for row in rows if math.isfinite(row["score"]) and row["score"]>0]
        # Changing sightline is particularly useful under occlusion. Keep a small route penalty.
        if visibility is not None:
            choice=self._choose_relook_position(geom,valid,visibility,scale)
        else:
            choice=max(valid,key=lambda v:v["score"]+.16*min(v["view_offset"],2.)-.027*v["meters"],default=None)
        if choice is not None:
            geom["relook_job"]["tilt"]=choice["tilt"]
        return choice,rows

    def _begin_return(self,obs):
        saved={k:getattr(self,k) for k in SUSPENDED_ROUTE}
        active=super()._begin_return(obs)
        if active and self._returning.get("unselected"):
            self._returning["saved"].update(saved)
            self._hint_returns+=1
            self._route_log(obs,"unselected_jepa_route_started",frame=self._returning["frame"],
                            tilt=self._returning["tilt"])
        return active

    def _capture_return(self,obs,job):
        result=super()._capture_return(obs,job)
        if job.get("unselected") and result:
            for item in self._cue_frames.values():
                if item.get("step")==int(obs.step_count) and item.get("retained_return",{}).get("source")==job["frame"]:
                    item["unselected_parent"]=job["frame"]
            self._route_log(obs,"unselected_relook_reached",source_frame=job["frame"])
        return result

    def _nav_action(self,obs):
        self._hint_pool()
        self._memory(obs)
        if self._returning is None and any(j.get("unselected") and j["status"]=="waiting"
                                          for j in self._retained.values()):
            self._begin_return(obs)
        job=self._returning
        if job is None or not job.get("unselected"):
            return super()._nav_action(obs)
        from agents.nav_agent import NavAgent
        follower=self.follower
        reach=follower.reach_m if follower is not None else None
        if follower is not None:
            follower.reach_m=min(reach,.27)
        try:
            action,arrived,stuck=NavAgent._nav_action(self,obs)
        finally:
            if follower is not None:
                follower.reach_m=reach
        if arrived and self.follower is not None:
            diff=math.remainder(job["yaw"]-self.follower.yaw,math.tau)
            pitch=self._early_mount_pitch+30*(self.calibrator.actions.count(4)-self.calibrator.actions.count(5))
            if abs(diff)>math.radians(18):
                action,arrived=(2 if diff>0 else 3),False
            elif abs(job["tilt"]-pitch)>16:
                action,arrived=(4 if job["tilt"]>pitch else 5),False
        if action in (1,2,3,4,5) and not stuck and int(obs.step_count)-job["started"]<MAX_RELOOK_ACTIONS:
            self._retained_offered=(int(obs.step_count),job["cid"],action)
            self._route_log(obs,"unselected_relook_action",frame=job["frame"],action=action)
            return action,False,False
        captured=arrived and self._capture_return(obs,job)
        saved=job.pop("saved")
        job["status"]="sent" if captured else "failed"
        self._returning=None
        self.__dict__.update(saved)
        if self.target_point is not None:
            self._metric_replan_required=True
        self._route_log(obs,"unselected_relook_resume",frame=job["frame"],captured=bool(captured))
        if self.target_point is not None and self._plan_to_target(obs):
            self._metric_replan_required=False
            return NavAgent._nav_action(self,obs)
        return None,False,False


def install_unselected_relook(agent):
    agent.__class__=type("UnselectedCueAgent",(UnselectedRelook,type(agent)),{})
