"""Recover a depth-supported ray near the reviewed point only, preserving native depth checks."""
import cv2
import numpy as np
from metric_instance_geometry import target_ray

def supported_pixel(bundle,mask,box,xy):
    z=bundle.metric_depth()
    if mask.shape!=z.shape or len(xy)!=2 or not np.isfinite(xy).all():return
    h,w=z.shape
    x,y=np.floor(np.array(xy)*[w,h]/1000).astype(int)
    if not (0<=x<w and 0<=y<h and mask[y,x] and np.isfinite(z[y,x]) and z[y,x]>.08):return
    if target_ray(bundle,xy,box,mask) is not None:return xy
    stable=mask & np.isfinite(z) & (np.abs(z-z[y,x])<=max(.045,.035*z[y,x]))
    _,component=cv2.connectedComponents(stable.astype(np.uint8),connectivity=4)
    layer=(component==component[y,x]).astype(np.uint8)
    interior=cv2.distanceTransform(layer,cv2.DIST_L2,5)
    yy,xx=np.where(interior>=2)
    distance=(xx-x)**2+(yy-y)**2
    for i in np.argsort(distance):
        if distance[i]>11**2:break
        uv=[float((xx[i]+.5)*1000/w),float((yy[i]+.5)*1000/h)]
        if target_ray(bundle,uv,box,mask) is not None:return uv

class PromptAnchor:
    def _bind_instance_anchor(self,cid):
        anchor=super()._bind_instance_anchor(cid)
        if anchor is not None or getattr(self,'_point_owner',None) is not self._proposal_queue:return anchor
        fid,_,box=self._metric_instance_inputs[cid]
        surface=self._surface.get(cid,{})
        key=(fid,surface.get('mid'))
        record=getattr(self,'_point_coordinates',{}).get(key)
        if not record or surface.get('fid')!=fid or surface.get('raw_hash')!=record['digest']:return
        step=self._geometry_frame_steps.get(fid)
        if step is None:step=self._cue_frames.get(fid,{}).get('step')
        if self._metric_instance_frame_verified.get(fid)!=(step,record['digest']):return
        frame=self._metric_instance_camera.frames.get(step)
        mask=surface.get('mask')
        if frame is None or not isinstance(mask,np.ndarray) or mask.ndim!=2:return
        uv=supported_pixel(frame.bundle,mask.astype(bool),box,record['xy'])
        if uv is None:return
        # Preserve the visual observation, original pixel, rejected-pixel ledger
        # and evaluation logic. Change only the geometric measurement ray.
        old=self._metric_instance_inputs[cid]
        try:
            self._metric_instance_inputs[cid]=(fid,uv,box)
            anchor=super()._bind_instance_anchor(cid)
        finally:
            self._metric_instance_inputs[cid]=old
        if anchor is not None:
            self._route_log(self._last_observation,'verified_interior_anchor',frame=fid,candidate=cid,uv=uv)
        return anchor
