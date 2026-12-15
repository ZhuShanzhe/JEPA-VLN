"""Source-bound recovery for a rejected range measurement and duplicate SAM intake."""
import hashlib
import cv2
import numpy as np
from metric_instance_geometry import target_ray


def supported_interior(bundle, pixel, box, mask):
    """A failed centre ray can move within its local, dominant foreground patch."""
    if not isinstance(mask,np.ndarray) or mask.ndim!=2 or pixel is None or len(pixel)!=2:
        return
    z=bundle.metric_depth()
    if z.shape!=mask.shape or not np.isfinite(pixel).all():
        return
    h,w=z.shape
    xy=np.array(pixel)*[w,h]/1000.
    x,y=np.floor(xy).astype(int)
    if not (0<=x<w and 0<=y<h and mask[y,x]):
        return
    mask=mask.astype(bool)
    if target_ray(bundle,pixel,box,mask) is not None:
        return
    # A truncated component has no reliable centre. Preserve the observation
    # for another view instead of assigning a new ray at a mixed boundary.
    if mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any():
        return
    # Do not cross the mask boundary to fill a gap. Ignore invalid depths.
    y0,x0=max(0,y-16),max(0,x-16)
    roi=np.s_[y0:y+17,x0:x+17]
    _,cc=cv2.connectedComponents(mask[roi].astype('uint8'),connectivity=8)
    component=cc==cc[y-y0,x-x0]
    depth=z[roi]
    yy,xx=np.indices(cc.shape)
    d2=(xx+x0+.5-xy[0])**2+(yy+y0+.5-xy[1])**2
    source=component & (d2<=25)
    valid=component & np.isfinite(depth) & (depth>.08)
    v=depth[valid & source]
    if v.size<max(6,.7*source.sum()):return
    median=float(np.median(v))
    stable=valid & (np.abs(depth-median)<=max(.045,.035*median))
    _,labels=cv2.connectedComponents(stable.astype('uint8'),connectivity=8)
    votes=np.bincount(labels[source],minlength=2)
    winner=1+int(np.argmax(votes[1:]))
    if votes[winner]<max(6,.7*v.size):return
    layer=labels==winner
    clearance=cv2.distanceTransform(component.astype('uint8'),cv2.DIST_L2,5)
    support=cv2.filter2D(layer.astype('float32'),-1,np.ones((3,3),np.float32),borderType=cv2.BORDER_CONSTANT)
    eligible=layer & (clearance>=1.5) & (support>=5) & (d2<=11**2)
    rows,cols=np.where(eligible)
    for idx in np.argsort(d2[rows,cols],kind='stable'):
        u,v=int(cols[idx])+x0,int(rows[idx])+y0
        uv=[(u+.5)*1000/w,(v+.5)*1000/h]
        if target_ray(bundle,uv,box,mask) is not None:
            return uv


class OriginGuard:
    def _source_tick(self,fid):
        step=self._geometry_frame_steps.get(fid)
        if step is None:step=self._cue_frames.get(fid,{}).get('step')
        return step

    def _bind_instance_anchor(self,cid):
        anchor=super()._bind_instance_anchor(cid)
        if anchor is not None:return anchor
        saved=self._metric_instance_inputs.get(cid)
        if not saved:return
        fid,pixel,box=saved
        surface=self._surface.get(cid,{})
        step=self._source_tick(fid)
        digest=surface.get('raw_hash')
        if (step is None or not digest or surface.get('fid')!=fid or
                self._metric_instance_frame_verified.get(fid)!=(step,digest)):return
        frame=self._metric_instance_camera.frames.get(step)
        if frame is None:return
        uv=supported_interior(frame.bundle,pixel,box,surface.get('mask'))
        if uv is None:return
        try:
            self._metric_instance_inputs[cid]=(fid,uv,box)
            anchor=super()._bind_instance_anchor(cid)
        finally:
            self._metric_instance_inputs[cid]=saved
        if anchor is not None:
            self._route_log(self._last_observation,'origin_depth_recovered',candidate=cid,
                            frame=fid,source=step,original=list(pixel),uv=uv)
        return anchor

    def _choose_high_level_target(self,obs,*args,**kwargs):
        if (not self._pending_resume and self._inbox and self.mode=='explore'
                and self.target_instance_id is None and not self._returning):
            action=self._priority_action(obs)
            if action is not None:return action
        return super()._choose_high_level_target(obs,*args,**kwargs)

    def _existing_origin(self,fid,mid,mask,goal_index):
        job=self._cue_frames.get(fid,{})
        step=self._source_tick(fid)
        rgb=job.get('rgb')
        if step is None or not rgb or mask is None or not mask.any():return
        if job.get('goal',self._last_observation.goal_text)!=self._last_observation.goal_text:return
        digest=hashlib.sha256(rgb).hexdigest()
        matches=[]
        for cid,s in self._surface.items():
            old=s.get('fid')
            if old is None or old==fid or s.get('raw_hash')!=digest or s.get('mid')!=mid:continue
            if self._source_tick(old)!=step or not np.array_equal(s.get('mask'),mask):continue
            if self._cue_frames.get(old,{}).get('goal',self._last_observation.goal_text)!=self._last_observation.goal_text:continue
            proposal=self._proposal_queue.get(cid)
            if not proposal or proposal.get('goal_index')!=goal_index:continue
            oid=self.instance_store._candidate_to_observation.get(cid)
            if oid is None or self.instance_store.instance_for_observation(oid) is None:continue
            matches.append(cid)
        if len(matches)==1:return matches[0]

    def _register_picked_candidates(self,resp,query,goal_index):
        from surface_mapper import unpack
        self._init_cues()
        if not self._cue_registering:
            return super()._register_picked_candidates(resp,query,goal_index)
        fid,ids=self._cue_registering
        keep=[]
        reused=[]
        for row in resp.get('candidates',[]):
            mid=row.get('mask_id')
            cid=None
            if row.get('frame_id')==fid and mid in ids and isinstance(row.get('surface_pixels'),dict):
                cid=self._existing_origin(fid,mid,unpack(row),goal_index)
            if cid is None:keep.append(row)
            else:reused.append((mid,cid))
        if not reused:return super()._register_picked_candidates(resp,query,goal_index)
        out=super()._register_picked_candidates(dict(resp,candidates=keep),query,goal_index)
        for mid,cid in reused:
            self._cue_known[(fid,mid)]=cid
            getattr(self,'_early_views',{}).get((fid,mid),{}).update(status='registered',cid=cid)
            self._route_log(self._last_observation,'origin_pick_reused',frame=fid,
                            source=self._source_tick(fid),mask_id=mid,candidate=cid)
        return out


def install_origin(agent):
    if not isinstance(agent,OriginGuard):
        agent.__class__=type('OriginAgent',(OriginGuard,type(agent)),{})
