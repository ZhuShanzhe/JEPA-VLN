"""Locate a reviewed instance using an RGB-D camera map kept in metres."""
from collections import OrderedDict
from dataclasses import dataclass
import math

import cv2
import numpy as np

from capture_geometry import SIDE, camera_points, relative_scale


# A map bridge may move with the SLAM coordinate frame, but neighbouring
# cameras must still agree on their relative motion before it can be used.
BRIDGE_TRANSLATION_M = .24
BRIDGE_ROTATION_DEG = 9.


def camera_matrix(hfov):
    focal = SIDE / (2 * math.tan(math.radians(hfov) / 2))
    return np.array([[focal, 0., SIDE/2], [0., focal, SIDE/2], [0., 0., 1.]])


def transform_point(pose, point):
    return pose[:3,:3] @ point + pose[:3,3]


def camera_coordinates(pose, point):
    return pose[:3,:3].T @ (point - pose[:3,3])


def rotation_angle(rotation):
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1.)/2., -1., 1.))))


def target_ray(bundle, pixel, box=None, mask=None):
    """Use only a connected depth layer around the reviewed ray."""
    pixel=np.asarray(pixel,dtype=float)
    if pixel.shape!=(2,) or not np.isfinite(pixel).all() or np.any((pixel<0)|(pixel>=1000)):
        return None
    xy=pixel*SIDE/1000.
    x,y=np.floor(xy).astype(int)
    depth=bundle.metric_depth()
    radius_limit=5 if mask is None else 11
    left,right=max(0,x-radius_limit),min(SIDE,x+radius_limit+1)
    top,bottom=max(0,y-radius_limit),min(SIDE,y+radius_limit+1)
    yy,xx=np.mgrid[top:bottom,left:right]
    radius=(xx+.5-xy[0])**2+(yy+.5-xy[1])**2
    use=radius<=radius_limit**2
    if box is not None:
        rect=np.asarray(box,dtype=float)
        if rect.shape!=(4,) or not np.isfinite(rect).all() or np.any(rect[2:]<=rect[:2]):
            return None
        use &= (xx+.5>=rect[0])&(yy+.5>=rect[1])&(xx+.5<=rect[2])&(yy+.5<=rect[3])
    if mask is not None:
        mask=np.asarray(mask,dtype=bool)
        if mask.shape!=depth.shape or not mask[y,x]:
            return None
        use &= mask[top:bottom,left:right]
    patch=depth[top:bottom,left:right]
    valid=use & np.isfinite(patch)
    seed=patch[valid & (radius<=5.)]
    if len(seed)<(3 if mask is None else 1):
        return None
    center=float(np.median(seed))
    band=max(.045,.035*center)
    if np.count_nonzero(abs(seed-center)<=band)<.70*len(seed):
        return None
    support=valid & (abs(patch-center)<=band)
    if support.sum()<6 or not np.isfinite(depth[y,x]) or abs(depth[y,x]-center)>band:
        return None
    # Keep the verified pixel's bearing. A box or mask centroid can cross a
    # silhouette onto the wall even when the chosen pixel is on the target.
    z=float(np.median(patch[support]))
    return (np.linalg.inv(camera_matrix(bundle.hfov)) @ np.r_[xy,1.])*z


@dataclass
class LocalFrame:
    bundle: object
    pose: np.ndarray
    component: int
    pitch_deg: float


@dataclass
class MetricAnchor:
    point: np.ndarray
    component: int
    source_step: int


def projected_agreement(anchor,bundle,relative):
    """Verify an actuator-derived pose against independently measured RGB-D."""
    sample=np.arange(3,SIDE,8)
    depth=anchor.bundle.metric_depth()
    y,x=np.meshgrid(sample,sample,indexing="ij")
    z=depth[y,x]
    focal=camera_matrix(bundle.hfov)[0,0]
    camera=np.stack([(x+.5-SIDE/2)*z/focal,(y+.5-SIDE/2)*z/focal,z],axis=-1)
    xyz=(camera-relative[:3,3])@relative[:3,:3]
    finite=np.isfinite(xyz).all(axis=-1)&(xyz[...,2]>.15)
    pixels=np.zeros(xyz.shape[:-1]+(2,))
    pixels[finite]=xyz[finite,:2]/xyz[finite,2:]*focal+SIDE/2
    inside=finite & np.all((pixels>=1)&(pixels<SIDE-1),axis=-1)
    if inside.sum()<140:
        return 0.
    nx,ny=np.floor(pixels[inside]).astype(int).T
    source=anchor.bundle.rgb[y[inside],x[inside]].astype(float)
    target=bundle.rgb[ny,nx].astype(float)
    if max(np.std(source,axis=0))<13:
        return 0.
    measured=bundle.metric_depth()[ny,nx]
    predicted=xyz[inside,2]
    agree=(abs(measured-predicted)<.045+.025*predicted)&(np.mean(abs(source-target),axis=-1)<25)
    if agree.sum()<105:
        return 0.
    cx,cy=nx[agree],ny[agree]
    spread=np.unique((cx//130)*4+cy//130)
    return float(agree.mean()) if len(spread)>=5 else 0.


def verified_actuator_pose(anchor,bundle,action):
    """Discrete simulator motion is a proposal that still needs sensor agreement."""
    pitch=math.radians(anchor.pitch_deg)
    hypotheses=[]
    if action in (2,3,4,5):
        axis=np.array([0.,-math.cos(pitch),math.sin(pitch)]) if action in (2,3) else np.array([1.,0.,0.])
        for direction in (-1,1):
            relative=np.eye(4)
            relative[:3,:3]=cv2.Rodrigues(axis*direction*math.pi/6)[0]
            hypotheses.append(relative)
    elif action==1:
        relative=np.eye(4)
        relative[:3,3]=.25*np.array([0.,math.sin(pitch),math.cos(pitch)])
        hypotheses.append(relative)
    if not hypotheses:
        return None
    hypotheses.append(np.eye(4))
    scores=np.asarray([projected_agreement(anchor,bundle,pose) for pose in hypotheses])
    best=np.argsort(scores)[-2:]
    if scores[best[-1]]>=.70 and scores[best[-1]]-scores[best[-2]]>=.16:
        return hypotheses[best[-1]]
    return None


class MetricCameraMap:
    """Track a short local map from RGB-D only. Failed tracking starts a new map."""
    def __init__(self):
        self.frames=OrderedDict()
        self.component=0
        self.reasons={}

    def add(self,bundle,action=None,pitch_deg=-15.):
        from calibrated_tracking import estimate_from_anchor

        step=bundle.step
        if step in self.frames:
            return self.frames[step]
        references=list(self.frames.values())[-3:][::-1]
        pose=None
        reason="new_component"
        for anchor in references:
            gap=step-anchor.bundle.step
            if gap<=0 or gap>3 or anchor.bundle.hfov!=bundle.hfov:
                continue
            if np.array_equal(anchor.bundle.rgb,bundle.rgb) and np.array_equal(anchor.bundle.depth_mm,bundle.depth_mm):
                pose=anchor.pose.copy()
                reason="identical_rgbd"
            else:
                view=dict(grid=camera_points(anchor.bundle.metric_depth(),bundle.hfov,stride=6),
                          c2w=np.eye(4),K=camera_matrix(bundle.hfov),stride=6)
                orders=(True,False) if action in (2,3,4,5) else (False,True)
                for wide in orders:
                    try:
                        tracking,detail=estimate_from_anchor(anchor.bundle.rgb,view,bundle.rgb,wide=wide)
                    except cv2.error:
                        tracking,detail=None,dict(reason="opencv_tracking_error")
                    reason=detail["reason"]
                    if tracking is None:
                        continue
                    rel=tracking[2]
                    # One simulator action is at most .25 m or 30 degrees.
                    # This uses only a motion envelope, never the actuator
                    # prediction as a replacement for a measured pose.
                    if (not np.isfinite(rel).all() or np.linalg.norm(rel[:3,3])>.35*gap
                            or rotation_angle(rel[:3,:3])>36.*gap):
                        reason="motion_envelope_rejected"
                        continue
                    pose=anchor.pose@rel
                    break
                if pose is None and gap==1:
                    relative=verified_actuator_pose(anchor,bundle,action)
                    if relative is not None:
                        pose=anchor.pose@relative
                        reason="sensor_verified_actuation"
            if pose is not None:
                frame=LocalFrame(bundle,pose,anchor.component,pitch_deg)
                break
        else:
            self.component+=1
            frame=LocalFrame(bundle,np.eye(4),self.component,pitch_deg)
        self.frames[step]=frame
        self.reasons[step]=reason
        if len(self.frames)>112:
            removed,_=self.frames.popitem(last=False)
            self.reasons.pop(removed,None)
        return frame

    def anchor(self,step,pixel,box=None,mask=None):
        frame=self.frames.get(step)
        if frame is None:
            return None
        sample=target_ray(frame.bundle,pixel,box,mask)
        if sample is None:
            return None
        return MetricAnchor(transform_point(frame.pose,sample),frame.component,step)


def rigid_pose(raw):
    raw=np.asarray(raw,dtype=float)
    if raw.shape!=(4,4) or not np.isfinite(raw).all():
        return None
    u,s,vt=np.linalg.svd(raw[:3,:3])
    r=u@vt
    if np.linalg.det(r)<.99 or s.min()<1e-6 or s.max()/s.min()>1.025:
        return None
    pose=np.eye(4)
    pose[:3,:3]=r
    pose[:3,3]=raw[:3,3]
    return pose


def bridge_to_snapshot(anchor, observations, scale):
    """Project using one current map frame, with independent recent support.

    observations is ordered newest first and contains (frame id, local
    optical pose, map optical pose) from one map revision. All local poses
    must belong to the target's local RGB-D component.
    """
    if not math.isfinite(scale) or scale<=0 or len(observations)<2:
        return None,"insufficient_metric_bridge"
    fid,live,raw_pose=observations[0]
    if live.component!=anchor.component:
        return None,"separate_local_map"
    reference=rigid_pose(raw_pose)
    if reference is None:
        return None,"nonrigid_map_camera"
    support=0
    saw_motion=False
    for _,old,old_raw in observations[1:]:
        if old.component!=anchor.component:
            continue
        historical=rigid_pose(old_raw)
        if historical is None:
            continue
        delta=camera_coordinates(live.pose,old.pose[:3,3])
        rot=live.pose[:3,:3].T @ old.pose[:3,:3]
        estimated=transform_point(reference,delta/scale)
        translation_error=np.linalg.norm(estimated-historical[:3,3])*scale
        angular_error=rotation_angle(historical[:3,:3].T@reference[:3,:3]@rot)
        if translation_error>BRIDGE_TRANSLATION_M or angular_error>BRIDGE_ROTATION_DEG:
            return None,"map_relative_pose_conflict"
        support+=1
        saw_motion |= np.linalg.norm(delta)>=.12 or rotation_angle(rot)>=15
    if not support or not saw_motion:
        return None,"insufficient_distinct_camera_baseline"
    return transform_point(reference,camera_coordinates(live.pose,anchor.point)/scale),f"validated_camera_{fid}"


def coherent_submap_observations(observations, scale):
    """Use independent cameras in the newest locally coherent submap.

    A shared image written under two submap ids is still one camera. When
    there is no same-submap baseline, defer rather than trusting a seam.
    """
    if not observations:
        return []
    latest=observations[0]
    fid,ref,pose,sid=latest
    accepted=[latest[:3]]
    seen={ref.bundle.step}
    saw_baseline=False
    for candidate in observations[1:]:
        other_id,other,other_pose,other_sid=candidate
        if (other_sid!=sid or other.component!=ref.component or
                other.bundle.step in seen or other_id==fid):
            continue
        combined=accepted+[candidate[:3]]
        consistent=True
        for _,previous,previous_pose in accepted:
            expected=camera_coordinates(previous.pose,other.pose[:3,3])
            observed=camera_coordinates(previous_pose,other_pose[:3,3])*scale
            local_rotation=previous.pose[:3,:3].T@other.pose[:3,:3]
            map_rotation=previous_pose[:3,:3].T@other_pose[:3,:3]
            if (np.linalg.norm(expected-observed)>BRIDGE_TRANSLATION_M or
                    rotation_angle(local_rotation.T@map_rotation)>BRIDGE_ROTATION_DEG):
                consistent=False
                break
        if not consistent:
            continue
        accepted=combined
        seen.add(other.bundle.step)
        saw_baseline |= (np.linalg.norm(other.pose[:3,3]-ref.pose[:3,3])>=.12 or
                         rotation_angle(ref.pose[:3,:3].T@other.pose[:3,:3])>=15.)
        if len(accepted)>=3:
            break
    return accepted if saw_baseline else []


def matching_snapshot_frames(local_map, snapshot, source_steps, expected_scale, stride):
    from map_views import rgb_aligned

    if expected_scale is None or not math.isfinite(expected_scale) or expected_scale<=0:
        return []
    observations=[]
    localized=sorted((row for row in snapshot if row.get("pose") is not None),
                     key=lambda row:int(row["frame_id"]),reverse=True)
    tagged=bool(localized and all(type(row.get("submap_id")) is int for row in localized))
    for row in localized[:12 if tagged else 8]:
        fid=int(row["frame_id"])
        frame=local_map.frames.get(source_steps.get(fid))
        raw=rigid_pose(row["pose"])
        if frame is None or raw is None or not rgb_aligned(row,frame.bundle.rgb,stride):
            if not observations:
                return []  # Follower anchors to this very latest mapped camera.
            continue
        meters=frame.bundle.metric_depth()[::stride,::stride]
        points=np.asarray(row["points"],dtype=float)
        if points.shape!=(meters.size,3):
            return []
        optical_z=((points-raw[:3,3])@raw[:3,2]).reshape(meters.shape)
        measured_scale=relative_scale(meters,optical_z)
        if measured_scale is None or abs(measured_scale/expected_scale-1.)>.20:
            if not observations or not tagged:
                return []
            continue
        observations.append((fid,frame,raw,row["submap_id"]) if tagged else (fid,frame,raw))
        if not tagged and len(observations)>=3:
            break
    if tagged:
        return coherent_submap_observations(observations,expected_scale)
    return observations

