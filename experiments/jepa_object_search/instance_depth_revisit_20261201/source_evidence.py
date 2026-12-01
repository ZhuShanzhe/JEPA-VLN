"""Acquire metric evidence for an already registered instance in one map snapshot."""
import math

import cv2
import numpy as np

from anchored_depth import box_center_support,raw_instance_surface,reference_support


def registered_mask_match(record,masks,grid_size=518):
    """Recover a native SAM mask for the original selection, by both centroid and ROI."""
    if record.pixel is None:
        return None
    pick=np.asarray(record.pixel,float)
    box=np.asarray(record.bbox,float)*1000./grid_size
    if pick.shape!=(2,) or not np.isfinite(pick).all():
        return None
    scores=[]
    for row in masks:
        b=np.asarray(row.get("bbox"),float)
        c=np.asarray(row.get("centroid"),float)
        if b.shape!=(4,) or c.shape!=(2,) or not np.isfinite(b).all() or not np.isfinite(c).all():
            continue
        if np.linalg.norm(pick-c)>35 or np.any(b[2:]<=b[:2]):
            continue
        inter=np.maximum(0.,np.minimum(box[2:],b[2:])-np.maximum(box[:2],b[:2])).prod()
        iou=inter/(np.prod(box[2:]-box[:2])+np.prod(b[2:]-b[:2])-inter)
        if iou>=.65:
            scores.append((iou,int(row["mask_id"])))
    scores.sort(reverse=True)
    if not scores or len(scores)>1 and scores[0][0]-scores[1][0]<.12:
        return None
    return scores[0][1]


def refresh_masked_point(client,record,scale):
    """Ask the native mapper to resample depth inside the uniquely matched saved mask."""
    fid=int(record.frame_id)
    meta,_=client.som_segment(fid)
    mid=registered_mask_match(record,meta.get("masks",[]))
    if mid is None:
        return None,"original_mask_not_uniquely_recovered"
    candidates=[row for row in client.pick_segment(fid,[mid]).get("candidates",[])
                if row.get("frame_id")==fid and row.get("mask_id")==mid and row.get("candidate_id")]
    if len(candidates)!=1:
        return None,"original_mask_depth_request_unavailable"
    geometry=client.resolve_candidate(candidates[0]["candidate_id"])
    spread=geometry.get("depth_std")
    if not geometry.get("found") or geometry.get("num_points",0)<12 or spread is None or not np.isfinite(spread) or float(spread)*scale>.18:
        return None,"original_mask_depth_insufficient"
    point=np.asarray(geometry.get("point"),float)*scale
    if point.shape!=(3,) or not np.isfinite(point).all():
        return None,"original_mask_depth_invalid"
    return point,"ok"


def read_source(client,frame):
    info,raw=client.get_frame_image(frame)
    if not info.get("found") or not raw:
        return None
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB) if image is not None else None


def source_packet(bridge,frame,rgb,box,point,scale,align,revision):
    """Use observations from the target's source pixels. Never fill holes with background depth."""
    try:
        image,depth,lookup,view,origin,rotation,pose=bridge.render(frame,rgb,scale,align)
    except bridge.MissingGeometry as exc:
        return None,dict(reason=str(exc),center_support=None)
    projected=bridge.project_box(box,view,origin,rotation,depth,source_lookup=lookup)
    if projected is None:
        anchor,status,center=None,"no_supported_projected_box",None
    else:
        anchor,status=bridge.supported_anchor(point,box,view,origin,rotation,depth,lookup,projected)
        center=box_center_support(depth,projected)
    quality=dict(legacy_anchor=status,center_support=center)
    if anchor is None and projected is not None:
        anchor,status=reference_support(point,box,view,origin,rotation,depth,lookup)
    if anchor is None:
        quality["resampled_rejection"]=status
        raw,status=raw_instance_surface(point,box,view,origin,rotation,depth,lookup)
        if raw is not None:
            anchor,support,source,z=raw
            lo,hi=support.min(axis=0),support.max(axis=0)+1
            if projected is not None:
                lo=np.minimum(projected[:2],lo)
                hi=np.maximum(projected[2:],hi)
            if np.min(hi-lo)<3:
                return None,dict(quality,reason="raw_source_crop_too_small")
            projected=np.r_[lo,hi].tolist()
            # Keep original RGB/point pairs in the supplemental measured pixels.
            native=cv2.resize(rgb,(bridge.GRID_SIZE,bridge.GRID_SIZE),interpolation=cv2.INTER_AREA)
            for (x,y),(sx,sy),d in zip(support,source,z):
                if depth[y,x]<=.05 or d<depth[y,x]:
                    depth[y,x]=d
                    image[y,x]=native[sy,sx]
    quality["reason"]=status
    if anchor is None:
        return None,quality
    x,y=(align@(pose[:3,3]/scale))[:2]
    direction=align@rotation[:,2]
    return dict(rgb=image,depth=depth,box=projected,anchor_xyz=anchor,scale=float(scale),
                map_pose=(float(x),float(y),math.atan2(direction[1],direction[0])),
                map_revision=revision),quality
