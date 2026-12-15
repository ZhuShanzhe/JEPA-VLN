"""Optional, source-grounded, no-GT visual review before an unchanged native report."""
from collections import OrderedDict
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/n) for n in ("claim_visual_20261130c","report_evidence_20261130","jepa_reid_v21/detector")]
from claim_visual import goal_category
from semantic_channel import SemanticChannel
from proposal_worker import ProposalWorker


def scaled(box, factor):
    box=np.asarray(box,float)
    mid=(box[:2]+box[2:])/2
    radius=(box[2:]-box[:2])*factor/2
    return np.clip(np.r_[mid-radius,mid+radius],0,518)


def overlap(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=float(np.prod(wh))
    aa=np.prod(a[2:]-a[:2]);bb=np.prod(b[2:]-b[:2])
    return float(inter/max(aa+bb-inter,1e-8))


def projected_box(src,box,cur):
    """Match target-adjacent structure at two real camera poses, without using class labels."""
    a=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(cur,cv2.COLOR_RGB2GRAY)
    surf=cv2.SIFT_create(nfeatures=800)
    ka,da=surf.detectAndCompute(a,None);kb,db=surf.detectAndCompute(b,None)
    if da is None or db is None or min(len(ka),len(kb))<16:return None
    def nearest(x,y):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(x,y,k=2) if m.distance < .72*n.distance}
    f,r=nearest(da,db),nearest(db,da)
    broad=scaled(box,1.8)
    matched=[(ka[i].pt,kb[j].pt) for i,j in f.items() if r.get(j)==i and np.all(np.asarray(ka[i].pt)>=broad[:2]) and np.all(np.asarray(ka[i].pt)<=broad[2:])]
    if len(matched)<12:return None
    pts=np.asarray(matched,np.float32)
    H,mask=cv2.findHomography(pts[:,0],pts[:,1],cv2.RANSAC,3)
    if H is None or int(mask.sum())<10 or mask.mean()<.75:return None
    keep=pts[mask.ravel().astype(bool),0]
    if cv2.contourArea(cv2.convexHull(keep))<.12*np.prod(box[2:]-box[:2]):return None
    x,y,u,v=box
    q=cv2.perspectiveTransform(np.array([[[x,y],[u,y],[u,v],[x,v]]],np.float32),H)[0]
    if not np.isfinite(q).all() or not cv2.isContourConvex(q.astype(np.float32)):return None
    area=abs(cv2.contourArea(q))
    if not .10*np.prod(box[2:]-box[:2])<=area<=6*np.prod(box[2:]-box[:2]):return None
    bbox=np.r_[q.min(0),q.max(0)]
    inside=np.clip(bbox,0,518)
    return inside if np.prod(inside[2:]-inside[:2])>.8*np.prod(bbox[2:]-bbox[:2]) else None


class ClaimControlVision:
    def __init__(self,device="cuda"):
        self.clip=SemanticChannel()
        self.det=None
        self.device=device
        self.cache=OrderedDict()
        self.episode=None
        self.pending=set()

    def close(self):
        self.clip.close()
        if self.det is not None:self.det.close()

    def _boxes(self,rgb,label):
        if self.det is None:self.det=ProposalWorker(ROOT/"b_verification/env/bin/python",ROOT,self.device,"base")
        rows=self.det.detect(np.ascontiguousarray(rgb,np.uint8),label)
        return [(np.asarray(row["xyxy"],float),float(row["score"])) for row in rows]

    def _source(self,agent,key,fid,box,label):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        meta,raw=agent.client.get_frame_image(fid)
        if not meta.get("found") or not raw:return None
        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None:return None
        rgb=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(518,518),interpolation=cv2.INTER_AREA)
        near=self.clip.score(rgb,box,label)
        around=self.clip.score(rgb,scaled(box,1.65),label)
        if near is None or around is None:return None
        det=self._boxes(rgb,label)
        matched = max((score for b,score in det if overlap(box,b)>=.25),default=0.)
        score=dict(crop=near,context=around,matched=round(matched,4),all_count=len(det))
        result=(rgb,score)
        self.cache[key]=result
        if len(self.cache)>32:self.cache.popitem(last=False)
        return result

    def evaluate(self,agent,obs,node):
        ep=getattr(obs,"episode_id",None)
        if ep!=self.episode:
            self.episode=ep;self.pending.clear();self.cache.clear()
        marker=(ep,int(node.iid))
        held=marker in self.pending
        label=goal_category(getattr(obs,"goal_text",""))
        evidence=dict(sources=[],scope="plain_category",current_boxes=None,current_bound=False,was_deferred=held)
        def reply(reason,hold=False):
            if hold:self.pending.add(marker)
            else:self.pending.discard(marker)
            return dict(decision="reobserve" if hold else "allow",reason=reason,evidence=evidence)
        if not label:return reply("unsupported_goal_type")
        try:
            srcs=[]
            seen=set();unavailable=False
            for oid in reversed(node.observation_ids):
                o=agent.instance_store.observations.get(oid)
                if o is None or o.frame_id is None or o.bbox is None:
                    unavailable=True;continue
                box=np.asarray(o.bbox,float)
                if box.shape!=(4,) or not np.isfinite(box).all() or min(box)<0 or max(box)>518 or min(box[2:]-box[:2])<7:
                    unavailable=True;continue
                fid=int(o.frame_id);key=(fid,tuple(box),label)
                if key in seen:continue
                seen.add(key)
                item=self._source(agent,key,fid,box,label)
                if item is None:
                    unavailable=True;continue
                rgb,score=item;srcs.append((rgb,box))
                evidence["sources"].append(dict(frame=fid,**score))
                if len(srcs)==3:break
            ss=evidence["sources"]
            def positive(s):
                return s["matched"]>=.45 and (s["crop"]["competing"]==label or s["context"]["competing"]==label or s["crop"]["minimum_margin"]<=.01)
            if any(positive(s) for s in ss):return reply("registered_region_supported")
            if not srcs or unavailable:return reply("incomplete_observations",held)
            def contrary(s):
                a,b=s["crop"],s["context"]
                same_alternative=(a["competing"]==b["competing"] and min(a["minimum_margin"],b["minimum_margin"])>0)
                return (s["matched"]<.45 and a["competing"]!=label and b["competing"]!=label and
                        (same_alternative or a["minimum_margin"]>=.025 and b["minimum_margin"]>=.015))
            if not held and not all(contrary(s) for s in ss):return reply("insufficient_contradiction")
            cur=getattr(obs,"rgb",None)
            if not isinstance(cur,np.ndarray) or cur.ndim!=3:return reply("current_rgb_unavailable",held)
            cur=cv2.resize(cur[:,:,:3],(518,518),interpolation=cv2.INTER_AREA)
            boxes=self._boxes(cur,label);evidence["current_boxes"]=len(boxes)
            for rgb,box in srcs:
                if not boxes:break
                proj=projected_box(rgb,box,cur)
                for b,confidence in boxes:
                    if proj is None or confidence<.40 or overlap(proj,b)<.25:continue
                    s=self.clip.score(cur,b,label)
                    if s is not None and (s["competing"]==label or s["minimum_margin"]<=.01):
                        evidence["current_bound"]=True
                        return reply("current_target_bound_to_registered_site")
            return reply("no_bound_target_and_source_context_contradicts",True)
        except (OSError,EOFError,RuntimeError,ValueError,TimeoutError,cv2.error) as exc:
            evidence["error"]=type(exc).__name__
            return reply("vision_unavailable",held)
