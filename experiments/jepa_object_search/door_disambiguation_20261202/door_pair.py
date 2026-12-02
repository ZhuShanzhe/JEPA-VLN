"""Validate distinct door masks and assign later metric observations to them."""
from itertools import permutations
import math

import numpy as np

MAX_DOOR_BOX_AREA = 420000


def intersection(a,b):
    return float(np.maximum(0.,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod())


def compatible_masks(rows,roi,*,max_box_area=MAX_DOOR_BOX_AREA):
    roi=np.asarray(roi,float)*1000/518
    results={}
    for row in rows:
        box=np.asarray(row.get("bbox"),float)
        center=np.asarray(row.get("centroid"),float)
        if box.shape!=(4,) or center.shape!=(2,) or not np.isfinite(box).all() or not np.isfinite(center).all():
            continue
        width,height=box[2:]-box[:2]
        if width<22 or height<36 or height/width<.65:
            continue
        if max_box_area is not None and width*height>max_box_area:
            continue
        shared=intersection(box,roi)
        if shared/(width*height)<.12 or shared/np.prod(roi[2:]-roi[:2])<.012:
            continue
        results[int(row["mask_id"])]=dict(box=box,center=center,coverage=shared/(width*height))
    return dict(sorted(results.items(),key=lambda r:-r[1]["coverage"])[:16])


def distinct(a,b):
    a,b=a["box"],b["box"]
    return intersection(a,b)/min(np.prod(a[2:]-a[:2]),np.prod(b[2:]-b[:2]))<.30


def reliable_depth(solution,scale):
    if not solution.get("found"):
        return None
    p=np.asarray(solution.get("point"),float)
    try:
        spread=float(solution["depth_std"])*scale
        count=int(solution["num_points"])
    except (TypeError,ValueError,KeyError):
        return None
    if p.shape!=(3,) or not np.isfinite(p).all() or not math.isfinite(spread) or spread<0 or spread>.26 or count<16:
        return None
    return p,spread,count


def match_world(old,new,scale):
    """One-to-one metric assignment with margin. Nearby competing matches stay pending."""
    if len(old)!=2 or len(new)!=2:
        return None
    d=np.linalg.norm(np.asarray(old)[:,None,:]-np.asarray(new)[None,:,:],axis=2)*scale
    options=sorted((float(d[0,p[0]]+d[1,p[1]]),p) for p in permutations(range(2)))
    p=options[0][1]
    err=[float(d[i,p[i]]) for i in range(2)]
    if max(err)>.48 or options[1][0]-options[0][0]<.24:
        return None
    return p,err


def match_partial(old,new,scale):
    """Either two mapped correspondences or one uniquely re-observed door from a known pair."""
    if len(old)==2 and len(new)==2:
        assignment=match_world(old,new,scale)
        return [(i,j,e) for i,(j,e) in enumerate(zip(*assignment))] if assignment else []
    if len(old)!=2 or len(new)!=1:
        return []
    d=np.linalg.norm(np.asarray(old)-np.asarray(new[0]),axis=1)*scale
    i,j=np.argsort(d)
    return [(int(i),0,float(d[i]))] if d[i]<=.35 and d[j]-d[i]>=.35 else []


def persistent_white_match(old,new,scale):
    """Link separately observed positive leaves without losing a previously mapped view."""
    if not old or not new:
        return []
    a=np.asarray([r["point"] for r in old])
    b=np.asarray([r["point"] for r in new])
    distances=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)*scale
    hits=[]
    for i,row in enumerate(old):
        j=int(np.argmin(distances[i]))
        d=float(distances[i,j])
        if row["white"]!=new[j]["white"] or row["white"]!="yes" or d>.30:
            continue
        if np.sum(distances[i]<d+.30)>1 or np.sum(distances[:,j]<d+.30)>1:
            continue
        hits.append((i,j,d))
    return hits


def changed_view(first,second,scale):
    return (math.dist(first[:2],second[:2])*scale>=.18 or
            abs(math.remainder(first[2]-second[2],math.tau))>=math.radians(27))


def region_rgb_agrees(frame,rgb,box,stride=6):
    """Check the exact region's independent point-map colors when the full scene fails alignment."""
    ys=np.array(frame["rows"],dtype=int)
    height=len(np.unique(ys))
    colors=np.asarray(frame["colors"])
    if height<4 or len(colors)!=len(ys) or len(colors)%height:
        return False
    width=len(colors)//height
    xs=np.tile(np.arange(width)*stride,height)
    pts=np.asarray(frame["points"])
    l,t,r,b=np.asarray(box,float)
    # Skip edges that may straddle two native masks.
    ok=(xs>=l+2)&(xs<r-2)&(ys>=t+2)&(ys<b-2)&(xs<rgb.shape[1])&(ys<rgb.shape[0])&np.isfinite(pts).all(1)
    if ok.sum()<16:
        return False
    old=colors[ok].astype(float)
    live=rgb[ys[ok],xs[ok]].astype(float)
    errors=np.abs(old-live).mean(1)
    return np.median(errors)<10 and np.mean(errors<23)>.75 and float(old.std(axis=0).max())>=8.
