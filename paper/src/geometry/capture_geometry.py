"""Keep RGB, depth and pose provenance together before asynchronous selection."""
from dataclasses import dataclass
from hashlib import sha256
from collections import OrderedDict
import math
import time

import cv2
import numpy as np


SIDE=518
RETAIN=112  # Longer than the original 80-action retained-review window.


def optical_pose(position,quaternion,pitch,height):
    """Sensor-frame to simulator frame, kept as provenance only."""
    p=np.asarray(position,dtype=float)
    q=np.asarray(quaternion,dtype=float)
    if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q,pitch,height]).all():
        return None
    magnitude=np.linalg.norm(q)
    if abs(magnitude-1.)>.02:
        return None
    x,y,z,w=q/magnitude
    body=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                   [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                   [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    c,s=math.cos(pitch),math.sin(pitch)
    rotation=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    result=np.eye(4)
    result[:3,:3]=body@rotation@np.diag([1,-1,-1])
    result[:3,3]=p+body@np.array([0,height,0])
    return result


def camera_points(depth, hfov, stride=1):
    side=depth.shape[0]
    f=side/(2*math.tan(math.radians(hfov)/2))
    y,x=np.mgrid[0:side:stride,0:side:stride].astype(np.float32)
    depth=depth[::stride,::stride]
    return np.stack([(x+.5-side/2)*depth/f,(y+.5-side/2)*depth/f,depth],axis=-1)


@dataclass
class FrameGeometry:
    step: int
    rgb: np.ndarray
    depth_mm: np.ndarray
    measured_pose: np.ndarray
    hfov: float
    points_local_m: np.ndarray

    def metric_depth(self):
        d=self.depth_mm.astype(np.float32)*.001
        d[self.depth_mm==0]=np.nan
        return d


def capture_bundle(obs,hfov,depth_scale,pitch,height,resize_rgb):
    if obs.rgb is None or getattr(obs,"depth",None) is None:
        return None
    depth=np.asarray(obs.depth,dtype=np.float32).squeeze()
    rgb=np.asarray(obs.rgb)
    if depth.ndim!=2 or depth.shape!=rgb.shape[:2] or depth.shape[0]!=depth.shape[1]:
        return None
    rgb=resize_rgb(rgb)
    depth=cv2.resize(depth,(SIDE,SIDE),interpolation=cv2.INTER_NEAREST)*depth_scale
    valid=np.isfinite(depth)&(depth>=.18)&(depth<7.5)
    if valid.sum()<32:
        return None
    mm=np.rint(np.where(valid,depth,0)*1000).astype(np.uint16)
    extras=getattr(obs,"extras",None) or {}
    pose=optical_pose(extras.get("agent_position"),extras.get("agent_rotation_xyzw"),pitch,height)
    from same_snapshot_relook import STRIDE
    points=camera_points(np.where(valid,depth,np.nan),hfov,STRIDE)
    return FrameGeometry(int(obs.step_count),rgb.copy(),mm,pose,hfov,points)


def relative_scale(depth_m,z_scene):
    """Use a same-frame depth ratio only where a single scale fits the samples."""
    z_scene=np.asarray(z_scene)
    if depth_m.shape!=z_scene.shape:
        return None
    valid=np.isfinite(depth_m)&np.isfinite(z_scene)&(depth_m>.18)&(z_scene>1e-4)
    if valid.sum()<120:
        return None
    values=depth_m[valid]/z_scene[valid]
    scale=float(np.median(values))
    if not 0<scale<20:
        return None
    y,x=np.nonzero(valid)
    h,w=valid.shape
    if np.unique((y>=h/2).astype(int)*2+(x>=w/2).astype(int)).size<3:
        return None
    errors=np.abs(values/scale-1.)
    return scale if float(np.quantile(errors,.75))<=.16 else None


class CaptureGeometry:
    def _feed_frame(self,obs):
        from frame_binding import vggt_rgb
        key=str(obs.episode_id)
        if key!=getattr(self,"_geometry_episode",None):
            self._geometry_episode=key
            self._capture_geometry=OrderedDict()
            self._geometry_frame_steps={}
            self._geometry_waited={}
        bundle=capture_bundle(obs,self._room_camera_hfov,self._obstacle_depth_factor,
                              math.radians(-self._obstacle_down),self._obstacle_camera_height,vggt_rgb)
        if bundle is not None:
            self._capture_geometry[bundle.step]=bundle
            if len(self._capture_geometry)>RETAIN:
                self._capture_geometry.popitem(last=False)
        result=super()._feed_frame(obs)
        info=self._last_feed_info or {}
        if info.get("is_keyframe") and type(info.get("frame_id")) is int:
            self._geometry_frame_steps[info["frame_id"]]=int(obs.step_count)
        return result

    def _tool_capture_frame(self):
        result=super()._tool_capture_frame()
        obs=self._last_observation
        if obs is not None and hasattr(self,"_geometry_frame_steps") and type(result.get("frame_id")) is int:
            self._geometry_frame_steps[result["frame_id"]]=int(obs.step_count)
        return result

    def _bind_source_bundle(self,job):
        from frame_binding import same_live_rgb
        fid=job["frame"]
        step=self._geometry_frame_steps.get(fid)
        if step is None:
            step=self._cue_frames.get(fid,{}).get("step")
        bundle=self._capture_geometry.get(step)
        original=job.get("orig")
        if bundle is None or not original or sha256(original).hexdigest()!=job.get("raw_hash"):
            return None
        raw=cv2.imdecode(np.frombuffer(original,np.uint8),cv2.IMREAD_COLOR)
        if raw is None or not same_live_rgb(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),bundle.rgb):
            return None
        return bundle

    def _same_snapshot_plan(self,obs,job,snapshot):
        bundle=self._bind_source_bundle(job) if hasattr(self,"_capture_geometry") else None
        if bundle is not None:
            job["bound_depth"]=bundle.metric_depth()
            if job.get("geometry_frame_step")!=bundle.step:
                job["geometry_frame_step"]=bundle.step
                job["recorded_camera_pose"]=bundle.measured_pose
                self._route_log(obs,"source_geometry_capture_bound",source_frame=job["frame"],
                                source_step=bundle.step,recorded_pose=bundle.measured_pose is not None)
        why=super()._same_snapshot_plan(obs,job,snapshot)
        # A read retry can pick up a queued source without spending a camera
        # action. If it is still absent, retain the original reacquisition path.
        if (bundle is not None and why=="source_frame_not_in_snapshot"
                and job["frame"] not in self._geometry_waited):
            self._geometry_waited[job["frame"]]=int(obs.step_count)
            time.sleep(.20)
            recent=self._read_relook_snapshot()
            if recent is not None and job["frame"] in recent[1]:
                why=super()._same_snapshot_plan(obs,job,recent)
            self._route_log(obs,"source_geometry_pending_read_retry",source_frame=job["frame"],result=why)
        return why

    def _frozen_source_geometry(self,obs,job,frame,revision):
        from same_snapshot_relook import STRIDE,snapshot_source
        bundle=self._bind_source_bundle(job) if hasattr(self,"_capture_geometry") else None
        original=snapshot_source(frame,job) if bundle is not None else None
        scale=self._metric_scale_value() if original is not None else None
        if original is not None and scale is not None and math.isfinite(scale) and scale>0:
            camera=original["c2w"]
            z=(original["grid"]-camera[:3,3])@camera[:3,2]
            tested=relative_scale(bundle.metric_depth()[::STRIDE,::STRIDE],z)
            if tested is not None and abs(tested/scale-1.)<=.20:
                rot=camera[:3,:3]
                u,_,vt=np.linalg.svd(rot)
                rotation=u@vt
                if np.linalg.det(rotation)>0:
                    local=bundle.points_local_m/scale
                    camera=camera.copy()
                    camera[:3,:3]=rotation
                    focal=SIDE/(2*math.tan(math.radians(bundle.hfov)/2))
                    intrinsic=np.array([[focal,0.,SIDE/2],[0.,focal,SIDE/2],[0.,0.,1.]])
                    measured=dict(grid=local@rotation.T+camera[:3,3],c2w=camera,K=intrinsic,stride=STRIDE)
                    last=getattr(self,"_surface_identity_snapshot",{})
                    fid=job["frame"]
                    self._surface_identity_snapshot=dict(token=(str(obs.episode_id),int(obs.step_count)),
                        frames={fid:frame},views={fid:(job["raw_hash"],measured)},revision=revision)
                    try:
                        from unselected_relook import UnselectedRelook
                        geom=UnselectedRelook._view_geometry(self,obs,job)
                    finally:
                        self._surface_identity_snapshot=last
                    if geom is not None:
                        # Only the SLAM camera and its verified metric scale
                        # enter planning. The recorded simulator pose is audit-only.
                        job["frame_metric_scale"]=float(scale)
                        job["frame_metric_scale_revision"]=dict(revision)
                        self._route_log(obs,"source_geometry_metric_validated",source_frame=fid,
                                        estimated_scale=tested,map_scale=scale)
                        return geom
        return super()._frozen_source_geometry(obs,job,frame,revision)


def install_capture_geometry(agent, sensors):
    rgb,depth=sensors.rgb,sensors.depth
    if (rgb.width!=depth.width or rgb.height!=depth.height or rgb.hfov!=depth.hfov
            or not np.allclose(rgb.position,depth.position) or not np.allclose(rgb.orientation,depth.orientation)):
        raise ValueError("same-frame geometry requires registered RGB and depth sensors")
    agent.__class__=type("SameFrameGeometryAgent",(CaptureGeometry,type(agent)),{})
