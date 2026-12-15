"""Only online RGB evidence can propose a new view. A proposal cannot register an object."""
from hashlib import sha256
from pathlib import Path
import os
import re
import sys

import cv2
import numpy as np

from unselected_relook import observation_key, relook_hint


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    inter = np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0., a[2:]-a[:2]).prod() + np.maximum(0., b[2:]-b[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.


def detector_caption(goal):
    # Keep the object and all attribute words. Match only the benchmark's
    # instruction wrapper; an unfamiliar instruction goes through verbatim.
    match = re.fullmatch(r"find exactly [\w-]+ distinct (.+?) objects?\.?",goal.strip(),re.I)
    return (match.group(1) if match else goal.rstrip(".")).strip()+"."


def clearance_review(memory, pose, downward_deg):
    if pose is None or downward_deg >= 30:
        return None
    sweep=memory.sweep(*pose)
    if sweep["state"]!="unknown" or memory.attempted(sweep["key"]):
        return None
    memory.mark_attempt(sweep["key"])
    return 5


def region_hint(masks, detections, selected, shape):
    h, w = shape[:2]
    choices = []
    for d in detections:
        box = np.array(d["xyxy"], dtype=float) / [w, h, w, h]
        if not np.isfinite(box).all() or d["score"] < .30:
            continue
        if any(m["mask_id"] in selected and iou(box, np.asarray(m["bbox"])/1000) >= .35 for m in masks):
            continue
        for m in masks:
            overlap = iou(box, np.asarray(m["bbox"])/1000)
            if m["mask_id"] not in selected and overlap >= .38:
                choices.append((overlap*d["score"], m))
    if choices:
        _, mask = max(choices, key=lambda x:x[0])
        return relook_hint(dict(mask_id=mask["mask_id"], xy=mask["centroid"], box=mask["bbox"],
                                reason="unclear", cue="Target-conditioned detector overlaps an unselected original SAM region."), selected)


LOCALIZE = ('Review the original RGB independently. The previously selected surface was rejected. '
            'If the requested physical object is visible elsewhere, give a tight box around that '
            'distinct visible part in full-image coordinates 0-1000. Do not box its support or the '
            'previously rejected object. Return JSON {"box":null or [left,top,right,bottom],"cue":"visible part"}.')


class ConflictView:
    def _make_fresh_candidate(self,obs,lease):
        fresh,pointing,depth=super()._make_fresh_candidate(obs,lease)
        original=lease["original"]
        if fresh is not None or not original.get("translate_after_review") or not pointing or depth is None:
            return fresh,pointing,depth
        from reacquire_relook import motion_region
        raw,box=pointing
        snapshot=lease.get("last_current_packet")
        if snapshot is None or snapshot[1]!=sha256(raw).digest():
            return fresh,pointing,depth
        fid=snapshot[0]
        if fid==lease["source"]["frame"]:
            return fresh,pointing,depth
        # Keep the original identity reference. Only the observation bearing
        # and its RGB-D source change; a rectangular motion region is never
        # allowed into registration or the report ledger.
        lease["source"]=dict(original,frame=fid,orig=raw,raw_hash=sha256(raw).hexdigest(),
                             box=box,mask_id=None,mask=motion_region(box),motion_region_only=True,unselected=True,
                             cid=f"visual_cue_{fid}",bound_depth=depth,step=int(obs.step_count),
                             xy=[500*(box[0]+box[2]),500*(box[1]+box[3])],translate_after_review=True)
        self._route_log(obs,"conflict_bearing_updated",source_frame=original["frame"],fresh_frame=fid)
        return fresh,pointing,depth

    def _report_found(self, instance_id=None):
        """Route native arrival and nearby dispatch through the same local observation check."""
        obs = self._last_observation
        node = self.instance_store.get(instance_id)
        if node is None or node.reported or getattr(self,"_verified_emission",None)==(id(obs),node.iid):
            return super()._report_found(instance_id)
        # A native active-goal arrival already includes a review of the live
        # image by the upper model. Preserve it when the local RGB-D tracker
        # alone has lost alignment. An explicit geometric contradiction still
        # holds the report. A world-state or side report cannot use this path.
        if getattr(self,"_arrival_transition_active",False) and node.iid==self.target_instance_id:
            from observed_report import current_evidence
            reasons=[]
            for row in self._metric_node_observations(node):
                self._bind_instance_anchor(row.candidate_id)
                _,reason=current_evidence(self,obs,row.candidate_id,node)
                reasons.append(reason)
            if reasons and all(r in ("missing_aligned_view","missing_source_or_new_view") for r in reasons):
                self._route_log(obs,"native_arrival_review_retained",instance=node.iid,reasons=reasons)
                return super()._report_found(instance_id)
        action = self._review_without_global_plan(obs,node.iid)
        if action is not None:
            return action
        self._stamp_pending_outcome("blocked:current_view_unverified",
                                    "Keep the instance. Obtain a supported local view before reporting.")
        self._route_log(obs,"native_report_waiting_for_view",instance=node.iid)
        for row in reversed(self._metric_node_observations(node)):
            self._remember_revisit(obs,row.candidate_id)
            break
        # The native discrete action set requires an action even on rejection.
        # Continue an already-planned leg when possible; never emit a claim here.
        if getattr(self.follower,"path",None):
            action, arrived = self.follower.next_action()
            if not arrived and action in (1,2,3) and (
                    action != 1 or self._forward_sweep(obs,self.follower,0)=="clear"):
                return action
        return 2

    def _conflict_cache(self):
        pool = self._hint_pool()
        if getattr(self, "_conflict_owner", None) is not pool:
            self._conflict_owner = pool
            self._conflict_seen = set()
        return self._conflict_seen

    def _goal_detector(self):
        if not hasattr(self, "_room_detector"):
            root = Path(__file__).resolve().parent.parent
            sys.path.insert(0, str(root/"jepa_reid_v21/detector"))
            from proposal_worker import ProposalWorker
            self._room_detector = ProposalWorker(root/"b_verification/env/bin/python", root,
                                                  os.getenv("OPENING_DEVICE","cuda"), mode="base")
        return self._room_detector

    def _store_relook_hint(self,obs,job,hint,rgb,overlay=None):
        super()._store_relook_hint(obs,job,hint,rgb,overlay)
        entry = self._hint_pool().get(observation_key(dict(hint,frame=job["fid"])))
        if entry is not None:
            entry["translate_after_review"] = True

    def _chat(self,obs,job,kind,prompt,images):
        if kind=="reacquire_source_view":
            lease=getattr(self,"_acquire_lease",None)
            raw=dict(images).get("current_rgb")
            if lease is not None and raw and type(job.get("fid")) is int:
                lease["last_current_packet"]=(job["fid"],sha256(raw).digest())
        result = super()._chat(obs,job,kind,prompt,images)
        if not isinstance(result,dict) or getattr(obs,"goal_type",None)=="image" or self._goal_images_payload():
            return result
        if kind not in ("native_cue_select","native_cue_appearance"):
            return result
        parts = dict(images)
        fid = job.get("fid")
        rgb = job.get("rgb") or parts.get("source_frame")
        if not rgb or not isinstance(fid,int):
            return result
        seen = self._conflict_cache()
        key = (kind,sha256(rgb).digest(),job["goal"],tuple(job.get("cids",[])))
        if key in seen:
            return result
        if kind == "native_cue_select" and isinstance(result.get("selected"),list):
            overlay = parts.get(f"som_{fid}")
            if not overlay:
                return result
            meta, check = self.client.som_segment(fid)
            if check != overlay or meta.get("frame_id") != fid:
                return result
            raw = cv2.imdecode(np.frombuffer(rgb,np.uint8),cv2.IMREAD_COLOR)
            if raw is None:
                return result
            selected = {r.get("mask_id") for r in result["selected"] if isinstance(r,dict)}
            rgb_array = cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
            detections = self._goal_detector().detect(rgb_array, detector_caption(job["goal"]))
            hint = region_hint(meta.get("masks",[]),detections,selected,rgb_array.shape)
            seen.add(key)
            if hint:
                self._store_relook_hint(obs,job,hint,rgb,overlay)
        elif (kind == "native_cue_appearance" and result.get("ownership")=="adjacent_only"
              and result.get("verdict") in ("UNCERTAIN","REJECT")):
            reply = super()._chat(obs,job,"conflict_adjacent_location","Task: "+job["goal"]+". "+LOCALIZE,
                                  [("source_frame",rgb)])
            if isinstance(reply,dict):
                seen.add(key)
                hint = relook_hint(dict(reply,mask_id=None,reason="unclear"),set())
                row = self._proposal_queue.get(job["cids"][0],{})
                old_box = row.get("bbox")
                if hint and old_box is not None and iou(hint["box"],np.asarray(old_box)/518.) < .50:
                    self._store_relook_hint(obs,job,hint,rgb)
        return result


def install(agent):
    from point_anchor import PromptAnchor
    from fallback_review import PointFallback
    from local_parallax import LocalParallax
    agent.__class__ = type("ConflictViewAgent",(PromptAnchor,PointFallback,LocalParallax,ConflictView,type(agent)),{})
