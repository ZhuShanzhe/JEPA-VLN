"""Local frozen visual evidence for suspect category claims; no simulator labels, outcomes or actions."""
import math
from pathlib import Path
import re
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/"report_evidence_20261130"),str(ROOT/"jepa_reid_v21/detector")]
from identity_evidence import category
from semantic_channel import SemanticChannel
from proposal_worker import ProposalWorker


def goal_category(text):
    label=category(text)
    if not label:return None
    # Evidence of an unqualified object class does not prove attributes, relation or image identity.
    words=re.findall(r"[a-z]+",str(text).lower())
    allowed={"find","exactly","distinct","objects","object","all","each","the","every","one","two","three","four",
        "five","six","seven","eight","nine","ten","a","an",label,label+"s",label+"es"}
    return label if set(words)<=allowed else None


def weak_shape(box):
    b=np.asarray(box,float)
    if b.shape!=(4,) or not np.isfinite(b).all() or min(b[2:]-b[:2])<=0:return False
    size=b[2:]-b[:2]
    return bool((min(b[:2])<=2 or max(b[2:])>=516) and max(size)/min(size)>=3)


def view_witnesses(detections,rgb_shape,yaw_deg,hfov=90):
    if yaw_deg is None or not math.isfinite(yaw_deg):return []
    h,w=rgb_shape[:2]
    results=[]
    for d in detections:
        x,y,u,v=np.array(d["bbox"],float)/[w,h,w,h]
        if not 0<=x<u<=1 or not 0<=y<v<=1:continue
        if d["score"]<.40 or max(u-x,v-y)<.12 or (u-x)*(v-y)<.003:continue
        if min(x,y)<.007 or max(u,v)>.993:continue
        offset=math.degrees(math.atan((x+u-1)*math.tan(math.radians(hfov/2))))
        results.append(dict(bearing=yaw_deg-offset,yaw=yaw_deg,area=(u-x)*(v-y),score=float(d["score"])))
    return results


def corroborated(current,previous):
    for now in current:
        for old in previous:
            ang=abs(math.remainder(now["yaw"]-old["yaw"],360))
            if 15<=ang<=75 and abs(math.remainder(now["bearing"]-old["bearing"],360))<=12 and .25<=now["area"]/old["area"]<=4:
                return True
    return False


class VisualClaimVerifier:
    def __init__(self,device="cuda"):
        self.clip=None
        self.dino=None
        self.device=device

    def close(self):
        if self.clip is not None:self.clip.close()
        if self.dino is not None:self.dino.close()
        self.clip=self.dino=None

    def source_trigger(self,rgb,box,label):
        if not weak_shape(box):return False
        if self.clip is None:self.clip=SemanticChannel()
        img=cv2.resize(rgb,(518,518),interpolation=cv2.INTER_AREA)
        s=self.clip.score(img,np.asarray(box,float),label)
        return None if s is None else s["minimum_margin"]>=.025

    def detect(self,rgb,category_name):
        if self.dino is None:
            self.dino=ProposalWorker(ROOT/"b_verification/env/bin/python",ROOT,self.device,"base")
        return self.dino.detect(np.ascontiguousarray(rgb[...,:3],dtype=np.uint8),category_name)

    def assess_rgb(self,label,rgb,*,triggered,pending,yaw_deg=None,previous=(),hfov=90):
        if not triggered and not pending:return dict(decision="allow",reason="native_claim_without_visual_conflict",witnesses=[])
        if not label or rgb is None:return dict(decision="unavailable",reason="pending_requires_recoverable_rgb_and_class",witnesses=[],required=True)
        try:
            detections=self.detect(rgb,label)
        except (OSError,TimeoutError,RuntimeError,EOFError,ValueError) as exc:
            return dict(decision="unavailable",reason="detector_"+type(exc).__name__,witnesses=[],required=True)
        current=view_witnesses(detections,rgb.shape,yaw_deg,hfov)
        ok=corroborated(current,previous)
        return dict(decision="verified" if ok else "reobserve",
                    reason="repeatable_current_site_category_bearing" if ok else "await_independent_positive_views",
                    witnesses=current,detected=len(detections))

    def assess(self,agent,obs,node,*,pending=False,yaw_deg=0.,previous=(),hfov=90):
        label=goal_category(getattr(obs,"goal_text",""))
        if pending:
            return self.assess_rgb(label,getattr(obs,"rgb",None),triggered=False,pending=True,yaw_deg=yaw_deg,previous=previous,hfov=hfov)
        if not label or len(node.observation_ids)!=1:
            return dict(decision="allow",reason="no_single_source_category_trigger",witnesses=[])
        rec=agent.instance_store.observations.get(node.observation_ids[0])
        if rec is None or rec.frame_id is None or rec.bbox is None or not weak_shape(rec.bbox):
            return dict(decision="allow",reason="no_clipped_singleton_trigger",witnesses=[])
        try:
            meta,data=agent.client.get_frame_image(rec.frame_id)
            if not meta.get("found") or not data:return dict(decision="unavailable",reason="source_frame_missing",witnesses=[])
            frame=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if frame is None:return dict(decision="unavailable",reason="source_frame_invalid",witnesses=[])
            suspect=self.source_trigger(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),rec.bbox,label)
            if suspect is None:return dict(decision="unavailable",reason="source_model_unavailable",witnesses=[])
        except (ValueError,RuntimeError,OSError,TimeoutError,cv2.error):
            return dict(decision="unavailable",reason="source_read_error",witnesses=[])
        return self.assess_rgb(label,getattr(obs,"rgb",None),triggered=suspect,pending=False,yaw_deg=yaw_deg,previous=previous,hfov=hfov)
