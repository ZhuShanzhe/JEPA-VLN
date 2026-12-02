"""Read aligned RGB and metric VGGT geometry for the existing local pose policy."""
import math
import time
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/"identity_stage4_geometry/provider"),str(ROOT/"jepa_reid_v21/association")]
from optics import skew_view
from map_views import rgb_aligned
from calibrated_tracking import estimate_from_anchor

SIZE=192
GRID_SIZE=518


class MissingGeometry(Exception):
    pass


def require(ok,reason):
    if not ok:
        raise MissingGeometry(reason)


def _pixels(points,origin,rotation):
    camera=(points-origin)@rotation
    z=camera[...,2]
    divisor=np.where(z>.04,z,np.nan)
    uv=SIZE/2*(1+camera[...,:2]/divisor[...,None])
    return uv,z


def _supported_surface(view):
    """Upsample only cells whose four reconstructed corners support a continuous surface."""
    points=view["grid"]
    stride=view["stride"]
    pose=view["c2w"]
    depth=(points-pose[:3,3])@pose[:3,2]
    ys,xs=np.mgrid[:GRID_SIZE,:GRID_SIZE]
    ii,jj=ys//stride,xs//stride
    ii1=np.minimum(ii+1,depth.shape[0]-1)
    jj1=np.minimum(jj+1,depth.shape[1]-1)
    valid=(ii<depth.shape[0]-1)&(jj<depth.shape[1]-1)
    z=np.stack([depth[ii,jj],depth[ii,jj1],depth[ii1,jj],depth[ii1,jj1]])
    lo=z.min(0)
    valid &= np.isfinite(z).all(0)&(lo>.05)&(z.max(0)-lo<.10+.09*lo)
    y,x=ys[valid],xs[valid]
    u,v=(x%stride)/stride,(y%stride)/stride
    weights=np.stack([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v])
    z=1/(weights/z[:,valid]).sum(0)
    pixels=np.stack([x+.5,y+.5,np.ones_like(z)],axis=1)
    rays=pixels@np.linalg.inv(view["K"]).T
    world=(rays*z[:,None])@pose[:3,:3].T+pose[:3,3]
    return world,y,x


def render(snapshot,rgb,scale,align,stride=6,*,live_rgb=None,alignment_check=rgb_aligned):
    rgb=np.asarray(rgb)
    require(rgb.ndim==3 and rgb.shape[2]>=3 and rgb.shape[0]==rgb.shape[1],"unknown_camera_crop")
    image=cv2.resize(rgb[:,:,:3],(GRID_SIZE,GRID_SIZE),interpolation=cv2.INTER_AREA)
    require(alignment_check(snapshot,image,stride),"rgb_pointmap_mismatch")
    view=skew_view(snapshot,float(scale),stride)
    require(view is not None,"uncalibrated_pointmap")
    expected=(GRID_SIZE+stride-1)//stride
    require(view["grid"].shape[:2]==(expected,expected),"unexpected_vggt_grid")
    pose=view["c2w"]
    tracking=None
    if live_rgb is not None:
        live=cv2.resize(np.asarray(live_rgb)[:,:,:3],(GRID_SIZE,GRID_SIZE),interpolation=cv2.INTER_AREA)
        geometry,tracking=estimate_from_anchor(image,view,live)
        if geometry is None:
            geometry,tracking=estimate_from_anchor(image,view,live,wide=True)
        require(geometry is not None,"current_rgb_not_localized")
        _,live_K,pose=geometry
    up=np.asarray(align,float)[2]
    require(abs(np.linalg.norm(up)-1)<.01,"invalid_gravity")
    forward=pose[:3,2]-np.dot(pose[:3,2],up)*up
    require(np.linalg.norm(forward)>.3,"near_vertical_optical_axis")
    forward/=np.linalg.norm(forward)
    rotation=np.column_stack([np.cross(forward,up),-up,forward])
    origin=pose[:3,3]-.19*up
    world,y,x=_supported_surface(view)
    colors=image[y,x]
    if live_rgb is not None:
        camera=(world-pose[:3,3])@pose[:3,:3]
        im=camera@live_K.T
        uv=im[:,:2]/np.where(im[:,2:3]>.05,im[:,2:3],np.nan)
        valid=np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<GRID_SIZE).all(1)
        which=np.flatnonzero(valid)
        col,row=uv[valid].astype(int).T
        fresh=live[row,col]
        photometric=np.abs(fresh.astype(float)-colors[valid]).mean(1)<=26.
        keep=which[photometric]
        world,y,x,colors=world[keep],y[keep],x[keep],fresh[photometric]
    uv,z=_pixels(world,origin,rotation)
    good=np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<SIZE).all(1)&(z>.05)&(z<10.)
    u,v=uv[good].astype(int).T
    linear=v*SIZE+u
    nearest=np.lexsort((z[good],linear))
    keep=nearest[np.r_[True,np.diff(linear[nearest])!=0]] if linear.size else nearest
    pix=np.flatnonzero(good)[keep]
    slots=linear[keep]
    dep=np.zeros(SIZE*SIZE,np.float32)
    img=np.zeros((SIZE*SIZE,3),np.uint8)
    src=np.full((SIZE*SIZE,2),-1,np.int32)
    dep[slots]=z[pix]
    img[slots]=colors[pix]
    src[slots]=np.column_stack([x[pix],y[pix]])
    require(len(slots)>=.15*SIZE*SIZE,"insufficient_current_geometry")
    return img.reshape(SIZE,SIZE,3),dep.reshape(SIZE,SIZE),src.reshape(SIZE,SIZE,2),view,origin,rotation,pose


def project_box(box,source_view,origin,rotation,depth,source_lookup=None,instance=None):
    b=np.asarray(box,float)
    if b.shape!=(4,) or not np.isfinite(b).all() or b[2]<=b[0] or b[3]<=b[1]:return None
    if source_lookup is not None:
        xs,ys=source_lookup.transpose(2,0,1)
        rr,cc=np.nonzero((xs>=b[0])&(xs<b[2])&(ys>=b[1])&(ys<b[3])&(depth>0))
    else:
        grid=source_view["grid"]
        stride=source_view["stride"]
        y,x=np.indices(grid.shape[:2])*stride
        selected=(x>=b[0])&(x<b[2])&(y>=b[1])&(y<b[3])&np.isfinite(grid).all(-1)
        points=grid[selected]
        if instance is None or len(points)<6:return None
        optical=source_view["c2w"][:3,2]
        target_depth=float((instance-source_view["c2w"][:3,3])@optical)
        points=points[np.abs((points-instance)@optical)<max(.12,.08*target_depth)]
        uv,z=_pixels(points,origin,rotation)
        ok=np.isfinite(uv).all(1)&(uv>=0).all(1)&(uv<SIZE).all(1)
        cc,rr=uv[ok].astype(int).T
        match=(depth[rr,cc]>0)&(abs(depth[rr,cc]-z[ok])<.10+.06*z[ok])
        cc,rr=cc[match],rr[match]
        if len(rr)<6:return None
    if len(rr)<6 or np.ptp(cc)<2 or np.ptp(rr)<2:return None
    return [int(cc.min()),int(rr.min()),int(cc.max()+1),int(rr.max()+1)]


def supported_anchor(point,source_box,view,origin,rotation,depth,source_lookup,local_box):
    """Select an actually supported source-box ray close to the registered metric 3D point."""
    source_box=np.asarray(source_box)
    p=np.asarray(point,float)
    if p.shape!=(3,) or not np.isfinite(p).all():return None,"invalid_registered_point"
    pos=(p-view["c2w"][:3,3])@view["c2w"][:3,:3]
    if pos[2]<=.05:return None,"registered_point_behind_camera"
    xy=(view["K"]@pos)[:2]/pos[2]
    if not ((xy>=source_box[:2]-1).all() and (xy<=source_box[2:]+1).all()):return None,"point_outside_original_registration"
    uv,z=_pixels(p[None],origin,rotation)
    if not np.isfinite(uv).all() or z[0]<=.05:return None,"point_outside_local_view"
    b=np.asarray(local_box)
    if not ((uv[0]>=b[:2]-2).all() and (uv[0]<=b[2:]+2).all()):return None,"point_outside_local_box"
    xs,ys=source_lookup.transpose(2,0,1)
    rr,cc=np.nonzero((xs>=source_box[0])&(xs<source_box[2])&(ys>=source_box[1])&(ys<source_box[3])&(depth>.05))
    if len(rr)<3:return None,"no_registered_depth_support"
    dz=depth[rr,cc]
    metric=np.column_stack([(cc+.5-96)*dz/96,(rr+.5-96)*dz/96,dz])
    target=(p-origin)@rotation
    separation=np.linalg.norm(metric-target,axis=1)
    nearby=(np.abs(dz-target[2])<=.08+.035*target[2])&(separation<=.10+.045*target[2])
    if not nearby.any():return None,"no_nearby_registered_surface"
    idx=int(np.argmin(np.where(nearby,separation,np.inf)))
    return (metric[idx]*[1,-1,1]).tolist(),"measured_registered_surface"


def project_native(agent,obs,node,*,stride=6,mapped_current_id=None):
    """Produces a 1.31 m virtual level view using only native RGB, reconstruction and estimated poses."""
    try:
        require(str(agent.episode_id)==str(obs.episode_id),"episode_mismatch")
        fid=(agent._last_feed_info or {}).get("frame_id") if mapped_current_id is None else mapped_current_id
        require(fid is not None,"no_current_frame_id")
        fid=int(fid)
        if getattr(agent,"_last_frontier_step",-1)!=int(obs.step_count):
            agent._ensure_decision_map_snapshot(obs,force=True)
        require(agent._last_frontier_step==int(obs.step_count),"stale_map_step")
        scale=agent._frontier_scale
        require(scale is not None and np.isfinite(scale) and scale>0,"unavailable_metric_scale")
        align=agent.align_R
        require(align is not None and np.shape(align)==(3,3),"no_map_gravity")
        revision=agent._frontier_server_revision
        require(isinstance(revision,dict),"no_map_revision")
        frames=agent.client.get_frame_points(stride=stride)
        require(agent.client.last_frame_snapshot_revision==revision,"different_pointmap_revision")
        lookup={int(f["frame_id"]):f for f in frames}
        anchor=fid
        if fid in lookup:
            result=render(lookup[fid],obs.rgb,scale,align,stride)
        else:
            require(mapped_current_id is None,"captured_current_frame_not_mapped")
            result=None
            recent=sorted((i for i in lookup if 0<fid-i<=18),reverse=True)[:3]
            for anchor in recent:
                meta,payload=agent.client.get_frame_image(anchor)
                if not meta.get("found") or not payload:continue
                raw=cv2.imdecode(np.frombuffer(payload,np.uint8),cv2.IMREAD_COLOR)
                if raw is None:continue
                try:
                    result=render(lookup[anchor],cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),scale,align,stride,live_rgb=obs.rgb)
                    break
                except MissingGeometry:continue
            require(result is not None,"current_frame_not_mapped_or_localized")
        img,dep,source,view,origin,rot,cur_pose=result
        aligned=align@(cur_pose[:3,3]/scale)
        direction=align@rot[:,2]
        pose=(float(aligned[0]),float(aligned[1]),math.atan2(float(direction[1]),float(direction[0])))
        box=None
        box_source=None
        for oid in reversed(list(getattr(node,"observation_ids",()))):
            rec=agent.instance_store.observations.get(oid)
            if rec is None or rec.bbox is None or rec.frame_id is None:continue
            of=int(rec.frame_id)
            if of==anchor:
                box=project_box(rec.bbox,view,origin,rot,dep,source_lookup=source)
            elif of in lookup:
                other=skew_view(lookup[of],scale,stride)
                if other is None:continue
                box=project_box(rec.bbox,other,origin,rot,dep,instance=np.asarray(rec.point)*scale)
            if box is not None:
                box_source="registered_current" if of==fid else "registered_3d_reprojection"
                break
        return dict(rgb=img,depth=dep,box=box,box_source=box_source,map_pose=pose,scale=float(scale),
                    frame_id=fid,step=int(obs.step_count),pitch_deg=0.,height_m=1.31,map_revision=dict(revision),
                    coverage=float(np.mean(dep>0)),source_frame_id=anchor,
                    map_calibration_mode="pose_free" if getattr(agent,"pose_free",False) else "native_gps_available_to_scale",
                    source="vggt_current_frame" if anchor==fid else "vggt_current_rgb_localized"),"ok"
    except MissingGeometry as ex:
        return None,str(ex)


def project_registered(agent,obs,node,*,stride=6):
    """Exact stored registration from the current map snapshot, separate from the current camera."""
    try:
        require(str(agent.episode_id)==str(obs.episode_id),"episode_mismatch")
        if getattr(agent,"_last_frontier_step",-1)!=int(obs.step_count):
            agent._ensure_decision_map_snapshot(obs,force=True)
        require(agent._last_frontier_step==int(obs.step_count),"stale_map_step")
        scale=agent._frontier_scale
        require(scale is not None and np.isfinite(scale) and scale>0,"unavailable_metric_scale")
        align=agent.align_R
        require(align is not None and np.shape(align)==(3,3),"no_map_gravity")
        rev=agent._frontier_server_revision
        require(isinstance(rev,dict),"no_map_revision")
        frames=agent.client.get_frame_points(stride=stride)
        require(agent.client.last_frame_snapshot_revision==rev,"different_pointmap_revision")
        lookup={int(v["frame_id"]):v for v in frames}
        for oid in reversed(list(getattr(node,"observation_ids",()))):
            rec=agent.instance_store.observations.get(oid)
            if rec is None or rec.frame_id is None or rec.bbox is None or int(rec.frame_id) not in lookup:continue
            fid=int(rec.frame_id)
            meta,data=agent.client.get_frame_image(fid)
            if not meta.get("found") or not data:continue
            buf=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if buf is None:continue
            try:img,dep,src,v,origin,rot,pose=render(lookup[fid],cv2.cvtColor(buf,cv2.COLOR_BGR2RGB),scale,align,stride)
            except MissingGeometry:continue
            box=project_box(rec.bbox,v,origin,rot,dep,source_lookup=src)
            if box is None:continue
            pos=align@(pose[:3,3]/scale)
            direction=align@rot[:,2]
            vector,check=supported_anchor(np.asarray(rec.point)*scale,rec.bbox,v,origin,rot,dep,src,box)
            return dict(rgb=img,depth=dep,box=box,box_source="registered_keyframe",scale=float(scale),
                        anchor_xyz=vector,anchor_status=check,
                        map_pose=(float(pos[0]),float(pos[1]),math.atan2(float(direction[1]),float(direction[0]))),
                        frame_id=fid,step=getattr(rec,"step",None),source_frame_id=fid,source="registered_keyframe",
                        coverage=float(np.mean(dep>0)),height_m=1.31,pitch_deg=0.,map_revision=dict(rev),map_calibration_mode=
                        "pose_free" if getattr(agent,"pose_free",False) else "native_gps_available_to_scale"),"ok"
        return None,"no_mapped_registered_view"
    except MissingGeometry as e:
        return None,str(e)


def project_current_after_capture(agent,obs,node):
    """Caller invokes this only for an active instance at an actual recovery/close-range trigger.

    One attempt per episode/step, including unsuccessful attempts. No simulator actions or
    sensors are issued or read. Capture/flush can change the timing of a mapping update.
    """
    begin=time.monotonic()
    key=(str(obs.episode_id),int(obs.step_count))
    if getattr(agent,"_jepa_capture_attempt_key",None)==key:
        return None,"capture_already_attempted_this_step"
    if node is None or getattr(node,"reported",False):
        return None,"capture_no_unreported_instance"
    if getattr(getattr(agent,"_last_observation",None),"step_count",None)!=int(obs.step_count):
        return None,"capture_wrong_observation_step"
    if str(agent.episode_id)!=str(obs.episode_id):return None,"capture_wrong_episode"
    agent._jepa_capture_attempt_key=key
    meta={"actual_new_capture":False,"flushed":False,"idle":False}
    agent._jepa_last_capture_metrics=meta
    try:
        info=agent._last_feed_info or {}
        if info.get("is_keyframe") and info.get("frame_id") is not None:
            fid=int(info["frame_id"])
        else:
            result=agent._tool_capture_frame()
            if result.get("frame_id") is None:return None,"native_capture_refused"
            fid=int(result["frame_id"])
            meta["actual_new_capture"]=not result.get("repeat",False)
        meta["captured_id"]=fid
        flushed=agent.client.flush_map()
        meta["flushed"]=bool(flushed.get("flushed"))
        meta["idle"]=bool(agent.client.wait_idle(timeout=12.,poll=.2))
        if not meta["idle"]:return None,"native_capture_mapping_busy"
        # The public refresh helper may reuse a pre-capture snapshot taken in this step.
        agent._plan_exploration(obs,select=False)
        packet,reason=project_native(agent,obs,node,mapped_current_id=fid)
        if packet is not None:packet["capture_metrics"]=meta
        return packet,reason
    finally:
        meta["seconds"]=round(time.monotonic()-begin,3)
