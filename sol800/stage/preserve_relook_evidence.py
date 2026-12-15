"""Review source-bound images from a relook route before changing camera angle."""
import math
import time
from hashlib import sha256

import cv2
import numpy as np

from frame_binding import same_live_rgb, vggt_rgb


BUFFER_SIZE = 24
REVIEW_LIMIT = 2
MAPPING_GRACE_SECONDS = 7


def ordered_frames(answer, offered):
    """Only allow frame IDs sent to the model. Keep the order it chose."""
    if not isinstance(answer,dict) or not isinstance(answer.get("ranked_frames"),list):
        return []
    return list(dict.fromkeys(i for i in answer["ranked_frames"] if type(i) is int and i in offered))


class PreserveRelookEvidence:
    def _remember_route_image(self,obs,job):
        buffer=job.setdefault("witness_frames",[])
        step=int(obs.step_count)
        if buffer and buffer[-1]["step"]==step:
            return buffer[-1]
        info=self._last_feed_info
        live=vggt_rgb(obs.rgb).copy()
        item=dict(step=step,live=live,ids=tuple(dict.fromkeys(
            i for i in (info.get("frame_id"),info.get("viewable_frame_id")) if type(i) is int)))
        buffer.append(item)
        del buffer[:-BUFFER_SIZE]
        return item

    def _attach_exact_route_frame(self,item,seen):
        for fid in item["ids"]:
            if fid in seen:
                continue
            header,raw=self.client.get_frame_image(fid)
            if not header.get("found") or header.get("frame_id",fid)!=fid or not raw:
                continue
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None or not same_live_rgb(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),item["live"]):
                continue
            seen.add(fid)
            return dict(item,fid=fid,raw=raw,digest=sha256(raw).hexdigest())
        return None

    def _candidate_route_frames(self,obs,job,current):
        # Preserve the last view at its real pose. The mapper is never fed old pixels as a new pose.
        fid=self._tool_capture_frame().get("frame_id")
        if type(fid) is int:
            current["ids"]=(fid,*current["ids"])
        buffer=job["witness_frames"]
        last=len(buffer)-1
        indices=sorted({last,max(0,last-1),max(0,last-2),last*2//3,last//3,0},reverse=True)
        seen={job["frame"]}
        eligible=[]
        for i in indices:
            row=self._attach_exact_route_frame(buffer[i],seen)
            if row is not None:
                eligible.append(row)
        return eligible

    def _choose_retained_frames(self,obs,job,frames):
        if len(frames)==1:
            return frames
        payload=[("original_unconfirmed_reference",job["orig"])]
        payload.extend((f"candidate_frame_{f['fid']}",f["raw"]) for f in frames)
        choices=[f["fid"] for f in frames]
        prompt=(
            f"Task: {obs.goal_text}. The first image is an earlier, unresolved object clue, near "
            f"pixel {job['xy']} on a 0–1000 scale. The clue description is {job.get('cue','an uncertain instance')}. "
            "The following images are actual views from different positions along the reobservation route. "
            "Compare image content independently of the path and the nominal destination. Rank up to two "
            "frames where the SAME potentially relevant physical object or part is easiest to identify. "
            "Watch for newly visible evidence near image edges or through openings. Do not prefer a "
            "different nearby object from the same category. A frame can be useful even if the evidence is "
            "partial. This choice only determines which RGB image to segment and verify. "
            f"Allowed frame IDs are {choices}. Return JSON {{\"ranked_frames\":[integer]}}."
        )
        out=self._chat(obs,dict(fid=frames[0]["fid"],step=int(obs.step_count),goal=obs.goal_text),
                       "retained_view_ranking",prompt,payload)
        ordered=ordered_frames(out,choices)
        by_id={f["fid"]:f for f in frames}
        return [by_id[i] for i in ordered] or frames[:1]

    def _chat(self,obs,job,kind,prompt,images):
        retained=job.get("retained_pre_turn")
        if kind!="native_cue_select" or not retained:
            return super()._chat(obs,job,kind,prompt,images)
        source=dict(images).get("source_frame")
        if source is None or sha256(source).hexdigest()!=retained["digest"]:
            return super()._chat(obs,job,kind,prompt,images)
        prompt+=(
            "\nThis is a preserved actual view from a reobservation route. The extra reference image "
            f"shows an earlier unresolved clue near {retained['xy']} in the REFERENCE, "
            f"described as {retained['cue']}. Select numbered regions from the current candidate image "
            "under the same visual standard. Prefer an independently recognizable part of the same "
            "unresolved object when visible, even if near an edge. Do not transfer an old mask's pixels "
            "or treat the reference as present-frame evidence. Also give "
            '"source_match_mask_id": integer or null in the JSON object. It may name only a mask in '
            '"selected" that you think belongs to that original clue; use null if uncertain.'
        )
        out=super()._chat(obs,job,kind,prompt,[*images,("earlier_clue_rgb",retained["reference"])])
        if isinstance(out,dict) and isinstance(out.get("selected"),list):
            chosen={r.get("mask_id") for r in out["selected"] if isinstance(r,dict)
                    and type(r.get("mask_id")) is int}
            mid=out.get("source_match_mask_id")
            if type(mid) is int and mid in chosen:
                retained["source_match"]=mid
        return out

    def _handoff_retained_frame(self,obs,job,row):
        fid=row["fid"]
        frame=self._cue_frames.get(fid)
        if frame is not None and frame.get("rgb") not in (None,row["raw"]):
            return False
        if frame is not None and frame.get("phase")=="pick":
            # Do not replace an in-flight official proposal's input or state.
            return False
        keys=("fid","step","goal","phase","due","retries","ids","cids","polled")
        step=int(obs.step_count)
        snap=dict(zip(keys,(fid,row["step"],obs.goal_text,"select",step,0,[],[],False)))
        snap["rgb"]=row["raw"]
        snap["retained_return"]=dict(source=job["frame"],rgb_sha256=row["digest"],
                                     source_region=self._cue_description(job)[0])
        snap["early_projection"]=None  # This frame completes an existing lease.
        retained=dict(digest=row["digest"],reference=job["orig"],xy=job["xy"],
                      cue=job.get("cue","the unresolved instance"))
        snap["retained_pre_turn"]=retained
        self._cue_frames[fid]=snap
        self._review_source(obs,snap)
        mid=retained.get("source_match")
        usable=mid is not None and any(mid in ids for _,ids in snap.get("groups",[]))
        if usable and snap.get("phase")=="pick":
            self._submit_pick(obs,snap)
            if self.client.get_frame_pose(fid) is None:
                self.client.flush_map()
                until=time.monotonic()+MAPPING_GRACE_SECONDS
                while time.monotonic()<until and self.client.get_frame_pose(fid) is None:
                    time.sleep(.25)
                if snap.get("phase")=="pick":
                    self._submit_pick(obs,snap)
        self._route_log(obs,"preserved_relook_review",source_frame=job["frame"],fresh_frame=fid,
                        captured_step=row["step"],matched_mask=mid,accepted_for_native_review=bool(usable),
                        next_phase=snap.get("phase"))
        return bool(usable)

    def _review_before_rotation(self,obs,job,current):
        frames=self._candidate_route_frames(obs,job,current)
        self._route_log(obs,"preserved_relook_shortlist",source_frame=job["frame"],
                        frames=[dict(id=r["fid"],step=r["step"]) for r in frames])
        if not frames:
            return False
        job["witness_reviewed"]=True
        for row in self._choose_retained_frames(obs,job,frames)[:REVIEW_LIMIT]:
            if self._handoff_retained_frame(obs,job,row):
                return True
        return False

    def _nav_action(self,obs):
        job=getattr(self,"_returning",None)
        if job is None or not job.get("snapshot_direct"):
            return super()._nav_action(obs)
        current=self._remember_route_image(obs,job)
        follower=self.follower
        at_view=(follower is not None and follower.distance_to_goal()<follower.reach)
        if at_view and not job.get("witness_reviewed") and not job.get("visibility_enforced"):
            pitch=self._early_mount_pitch+30*(self.calibrator.actions.count(4)-self.calibrator.actions.count(5))
            self._route_log(obs,"preserved_relook_pre_rotation",source_frame=job["frame"],
                            pitch=pitch,requested_pitch=job["tilt"],
                            heading_error=round(math.degrees(math.remainder(job["yaw"]-follower.yaw,math.tau)),1))
            if self._review_before_rotation(obs,job,current):
                return self._resume_after_snapshot(obs,job,True,"retained_view_submitted_before_rotation")
        return super()._nav_action(obs)


def install_evidence_retention(agent):
    agent.__class__=type("PreserveRelookEvidenceAgent",(PreserveRelookEvidence,type(agent)),{})
