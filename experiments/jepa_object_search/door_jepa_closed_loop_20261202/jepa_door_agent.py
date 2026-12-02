"""White-door identity from frozen view prediction, with native semantic review and reporting."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/part) for part in ("door_disambiguation_20261202","door_jepa_identity_20261202")]
from door_agent import DoorEvidenceAgent,read_source,sensor_bridge
from door_pair import changed_view
from door_perception import measure
from reuse_matcher import FrozenDoorMatcher,nominate


class JepaDoorAgent(DoorEvidenceAgent):
    geometric_cross_view_identity=False
    # A soft appearance score cannot bridge a grossly inconsistent map.
    max_map_disagreement_m=1.25

    def _review_init(self):
        super()._review_init()
        self._jepa_reference={}
        self._jepa_pose={}
        self._jepa_pair_cache={}
        self._jepa_report_cache={}

    @staticmethod
    def _encoded(frame):
        if not hasattr(frame,"jepa_jpeg"):
            # Use the same raster as the native SAM boxes and the offline replay panel.
            rgb=cv2.resize(frame.rgb,(518,518),interpolation=cv2.INTER_AREA)
            ok,data=cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("could not encode mapped RGB")
            frame.jepa_jpeg=data.tobytes()
        return frame.jepa_jpeg

    def _score(self,old,prior,previous_pose,source,rows,pose):
        key=(old.frame,prior["native"]["candidate_id"],source.frame,
             tuple(r["native"]["candidate_id"] for r in rows))
        if key not in self._jepa_pair_cache:
            if not hasattr(self,"_jepa_worker"):
                self._jepa_worker=FrozenDoorMatcher()
            # The archived head uses clockwise heading deltas, while aligned map yaw increases leftward.
            yaw=math.degrees(math.remainder(previous_pose[2]-pose[2],math.tau))
            out=self._jepa_worker.compare(self._encoded(old),prior["native"]["bbox"],self._encoded(source),
                        [row["native"]["bbox"] for row in rows],yaw)
            if len(self._jepa_pair_cache)>=48:
                del self._jepa_pair_cache[next(iter(self._jepa_pair_cache))]
            self._jepa_pair_cache[key]=out
        return self._jepa_pair_cache[key]

    def _match_frame(self,obs,old,prior,previous_pose,source,rows,pose,scale,*,identity_only=False):
        compatible=np.empty((len(prior),len(rows)),float)
        deficits=np.empty_like(compatible)
        thresholds=[]
        for i,ref in enumerate(prior):
            out=self._score(old,ref,previous_pose,source,rows,pose)
            if len(out.get("scores",[]))!=len(rows):
                return []
            compatible[i]=out["scores"]
            thresholds.append(out["threshold"])
            deficits[i]=[float(np.linalg.norm(ref["point"]-r["point"])*scale) for r in rows]
        hits=[]
        for i,ref in enumerate(prior):
            j=nominate(compatible[i],thresholds[i])
            if j is None:
                continue
            colors=(ref["white"],rows[j]["white"])
            if not identity_only and ("yes" not in colors or "no" in colors):
                continue
            if nominate(compatible[:,j],thresholds[i])!=i or deficits[i,j]>self.max_map_disagreement_m:
                continue
            hit=(j,float(compatible[i,j]),float(deficits[i,j]))
            hits.append((i,*hit) if identity_only else hit)
        self._door_event(obs,"door_jepa_identity_scores",reference_action=int(old.step)+1,current_action=int(source.step)+1,
                         scores=np.round(compatible,4).tolist(),map_gaps_m=np.round(deficits,3).tolist(),
                         reference_colors=[r["white"] for r in prior],current_colors=[r["white"] for r in rows],
                         threshold=round(float(thresholds[0]),6),nominated=len(hits))
        return hits

    def _match_remembered_white(self,obs,group,source,rows,pose,scale):
        group.distinct_pair_seen |= len(rows)==2
        self._jepa_pose[source.frame]=pose
        first_visit=source.frame not in group.memory
        matches={}
        if rows and group.distinct_pair_seen and first_visit:
            for old,previous_pose,eligible in list(group.memory.values())[-4:]:
                if not changed_view(previous_pose,pose,scale):
                    continue
                previous,_=measure(self.client,[r for r in old.candidates if r["native"]["candidate_id"] in eligible],scale)
                if previous:
                    for j,score,gap in self._match_frame(obs,old,previous,previous_pose,source,rows,pose,scale):
                        if j not in matches or matches[j][0]<score:
                            matches[j]=(score,gap)
        if rows:
            group.memory[source.frame]=(source,pose,{r["native"]["candidate_id"] for r in rows})
        if matches:
            self._door_event(obs,"door_cross_view_matched",errors_m=[round(v[1],3) for v in matches.values()],
                             verified_white=len(matches),provisional_white=0,matched=len(matches),method="frozen_heading_jepa")
        return [rows[j] for j in sorted(matches)]

    def _stage_matched_doors(self,obs,source,rows):
        before=set(self._door_confirmed)
        result=super()._stage_matched_doors(obs,source,rows)
        for iid in set(self._door_confirmed)-before:
            node=self.instance_store.get(iid)
            candidates={r["native"]["candidate_id"]:r for r in rows}
            record=next((self.instance_store.observations.get(j) for j in reversed(node.observation_ids)
                         if getattr(self.instance_store.observations.get(j),"candidate_id",None) in candidates),None) if node else None
            if record is not None:
                self._jepa_reference[iid]=(source,candidates[record.candidate_id],self._jepa_pose[source.frame])
        return result

    def _report_visual_bound(self,obs,node):
        ref=self._jepa_reference.get(node.iid)
        if ref is None:
            return False,"no_persisted_jepa_registration"
        key=(int(obs.step_count),node.iid)
        if key in self._jepa_report_cache:
            return self._jepa_report_cache[key]
        try:
            value=self._verify_current(obs,node,*ref)
        except (OSError,ValueError,EOFError,RuntimeError,cv2.error) as exc:
            value=(False,"jepa_live_backend_"+type(exc).__name__)
        self._jepa_report_cache={key:value}
        return value

    def _verify_current(self,obs,node,old,ref,old_pose):
        current=cv2.resize(obs.rgb[...,:3],(518,518),interpolation=cv2.INTER_AREA)
        prior=cv2.resize(old.rgb,(518,518),interpolation=cv2.INTER_AREA)
        if ref["white"]=="yes" and np.abs(current[::8,::8].astype(float)-prior[::8,::8]).mean()<=3.:
            return True,"same_registered_rgb_view"
        packet,reason=sensor_bridge.project_native(self,obs,node)
        if packet is None:
            packet=self._relocalize(obs,node,reason)
        if packet is None or packet.get("source")!="vggt_current_frame":
            packet,reason=self._capture_current(obs,node)
        if packet is None or packet.get("source")!="vggt_current_frame":
            return False,"current_exact_mapped_frame_unavailable"
        fid=int(packet["frame_id"])
        frames={int(f["frame_id"]):f for f in self.client.get_frame_points(stride=6)}
        if self.client.last_frame_snapshot_revision!=packet["map_revision"] or fid not in frames:
            return False,"current_geometry_revision_changed"
        rgb=read_source(self.client,fid)
        if rgb is None:
            return False,"current_mapped_rgb_missing"
        mapped=cv2.resize(rgb,(518,518),interpolation=cv2.INTER_AREA)
        if np.abs(current[::8,::8].astype(float)-mapped[::8,::8]).mean()>3.:
            return False,"current_mapped_rgb_not_live"
        updated,_=measure(self.client,[ref],packet["scale"])
        if not updated:
            return False,"registered_door_geometry_unavailable"
        source=SimpleNamespace(frame=fid,step=int(obs.step_count),rgb=rgb,selections=None,candidates=None,
                               earlier_rows=updated,earlier_rgb=old.rgb,roi=np.array([38,52,480,476]))
        measured=self._metric_frame(obs,source,packet,frames)
        if measured is None or not measured[0]:
            return False,"no_eligible_current_sam_mask"
        rows,pose,_=measured
        matches=self._match_frame(obs,old,updated,old_pose,source,rows,pose,packet["scale"])
        if len(matches)!=1:
            return False,"current_jepa_match_ambiguous"
        if rows[matches[0][0]]["white"]!="yes":
            return False,"live_door_color_uncertain"
        return True,"frozen_jepa_live_same_door"
