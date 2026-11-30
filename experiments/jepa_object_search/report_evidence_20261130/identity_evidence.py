"""Observe source crops and repeated claim sites without access to evaluator outcomes."""
from dataclasses import dataclass
import math
import re

import cv2
import numpy as np

VOCAB=("clock","mirror","painting","door","lamp","chair","sofa","table","cabinet","bed","plant",
       "toilet","sink","refrigerator","television","bathtub","vase","shelf","bench","book",
       "pillow","towel","window","poster","photograph","curtain","wall","floor","ceiling","countertop")
ALIASES={"couch":"sofa","picture":"painting","paintings":"painting","light fixture":"lamp","tv":"television"}


def category(text):
    s=str(text or "").casefold()
    s=re.sub(r"\.n\.\d+","",s).replace("_"," ")
    for old,new in ALIASES.items():s=re.sub(r"\b"+old+r"s?\b",new,s)
    hits={t for t in VOCAB if re.search(r"\b"+t+r"(?:s|es)?\b",s)}
    return hits.pop() if len(hits)==1 else None


def iou(a,b):
    ext=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=float(np.prod(ext))
    return inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter+1e-8)


@dataclass
class Source:
    fid:int
    box:object
    xy:object
    desc:object
    semantic:object


def make_source(fid,box,rgb,label,classify):
    b=np.asarray(box,float)
    if b.shape!=(4,) or not np.isfinite(b).all() or np.min(b)<0 or np.max(b)>518 or min(b[2:]-b[:2])<8:return None
    if not isinstance(rgb,np.ndarray) or rgb.size==0 or rgb.ndim!=3 or rgb.shape[0]!=rgb.shape[1]:return None
    image=cv2.resize(rgb[:,:,:3],(518,518),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    key,desc=cv2.SIFT_create(nfeatures=650).detectAndCompute(gray,None)
    sem=classify(image,b,label) if label else None
    return Source(int(fid),b,np.array([k.pt for k in key],np.float32).reshape(-1,2),desc,sem)


def same_view_instance(a,b):
    if a.fid==b.fid:
        return "same" if iou(a.box,b.box)>.88 else "distinct" if iou(a.box,b.box)<.03 else "unknown"
    if max(np.prod(s.box[2:]-s.box[:2]) for s in (a,b))>518**2*.55:return "unknown"
    if min(len(a.xy),len(b.xy))<16:return "unknown"
    bf=cv2.BFMatcher()
    def mutual(x,y):
        return {m.queryIdx:m.trainIdx for m,n in bf.knnMatch(x,y,k=2) if m.distance<.74*n.distance}
    f=mutual(a.desc,b.desc);r=mutual(b.desc,a.desc)
    pairs=[(i,j) for i,j in f.items() if r.get(j)==i]
    if len(pairs)<17:return "unknown"
    u,v=np.array(pairs).T
    src,dst=a.xy[u],b.xy[v]
    cv2.setRNGSeed(10)
    H,mask=cv2.findHomography(src,dst,cv2.RANSAC,3)
    if H is None or mask is None:return "unknown"
    take=mask.ravel().astype(bool)
    if take.sum()<14 or take.mean()<.58:return "unknown"
    si,di=src[take],dst[take]
    def inside(pts,box):return ((pts>=box[:2])&(pts<=box[2:])).all(1)
    ia,ib=inside(si,a.box),inside(di,b.box)
    both=ia&ib
    if both.sum()<6 or (~ia&~ib).sum()<5:return "unknown"
    for points,box in ((si,a.box),(di,b.box)):
        if cv2.contourArea(cv2.convexHull(points[both]))<.09*np.prod(box[2:]-box[:2]):return "unknown"
    l,t,r,bottom=a.box
    quad=np.float32([[l,t],[r,t],[r,bottom],[l,bottom]])[None]
    mapped=cv2.perspectiveTransform(quad,H)[0]
    if not np.isfinite(mapped).all():return "unknown"
    expected=np.r_[mapped.min(0),mapped.max(0)]
    return "same" if iou(expected,b.box)>=.63 else "unknown"


class ClaimLedger:
    def __init__(self):
        self.sent=[]

    def assess(self,records,station,goal_index=None,complete=True):
        previous=self.sent[-1] if self.sent else None
        if previous and station is not None and previous["station"]==station and previous["goal_index"]==goal_index:
            # A frame can contain two adjacent real objects. A distinct co-visible
            # pair vetoes the visual-identity interpretation of the same station.
            if not any(a.fid==b.fid and same_view_instance(a,b)=="distinct"
                       for a in records for b in previous["sources"]):
                return "unchanged_report_site"
        for prior in self.sent:
            if goal_index is not None and prior["goal_index"] is not None and goal_index!=prior["goal_index"]:continue
            verdicts={same_view_instance(a,b) for a in records for b in prior["sources"]}
            if "same" in verdicts and "distinct" not in verdicts:return "registered_crop_and_context_repeat"
        if complete and records and all(s.semantic is not None and s.semantic["strong_conflict"] for s in records):
            return "source_crop_class_conflict"
        return None

    def add(self,claim,station,records,reason,goal_index=None):
        self.sent.append(dict(claim=claim,station=station,sources=records,reason=reason,goal_index=goal_index))

    def quota(self,raw_count):
        pending=sum(bool(r["reason"]) for r in self.sent)
        return {"confirmed":max(0,int(raw_count)-pending),"pending":pending}
