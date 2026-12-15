"""Reassociate an unreported, poorly localized sighting with a verified RGB-D observation."""
import numpy as np
import cv2
from metric_instance_geometry import camera_matrix

def project_support(src,mask,dst,other):
    y,x=np.nonzero(mask)
    count=len(x)
    if count<24:return (0.,0)
    # Deterministic subsample for very large segmentation masks.
    if count>16000:
        ids=np.linspace(0,count-1,16000,dtype=int)
        x,y=x[ids],y[ids]
    z=src.bundle.metric_depth()[y,x]
    rays=np.column_stack((x+.5,y+.5,np.ones(len(x)))) @ np.linalg.inv(camera_matrix(src.bundle.hfov)).T
    t=np.linalg.solve(dst.pose,src.pose)
    pts=(rays*z[:,None]) @ t[:3,:3].T+t[:3,3]
    valid=(z>0)&np.isfinite(z)&np.isfinite(pts).all(axis=1)&(pts[:,2]>.05)
    q=pts[valid]@camera_matrix(dst.bundle.hfov).T
    h,w=other.shape
    u,v=np.floor(q[:,:2]/q[:,2:]).astype(int).T
    keep=(u>=0)&(u<w)&(v>=0)&(v<h)
    u,v=u[keep],v[keep]
    observed=dst.bundle.metric_depth()[v,u]
    same=other[v,u] & (observed>0)&(np.abs(observed-q[keep,2])<=.08)
    return (float(same.sum()/len(x)),int(np.unique(v[same]*w+u[same]).size))

def proof(f,m,g,n):
    if (f.component!=g.component or f.bundle.step==g.bundle.step or
        not all(np.isfinite(t.pose).all() for t in (f,g))):return
    try:
        a,b=project_support(f,m,g,n),project_support(g,n,f,m)
    except np.linalg.LinAlgError:return
    if min(a[0],b[0])>=.40 and min(a[1],b[1])>=24:
        return dict(forward=a,reverse=b)

class SurfaceRebind:
    def _rebind_view(self,cid):
        saved=self._metric_instance_inputs.get(cid)
        if not saved:return
        fid=saved[0]
        s=self._surface.get(cid,{})
        step=self._source_tick(fid)
        frame=self._metric_instance_camera.frames.get(step)
        digest=s.get('raw_hash')
        mask=s.get('mask')
        if (frame is None or step is None or not digest or s.get('fid')!=fid or
            self._metric_instance_frame_verified.get(fid)!=(step,digest) or
            not isinstance(mask,np.ndarray) or mask.ndim!=2):return
        h,w=frame.bundle.rgb.shape[:2]
        if mask.shape!=(h,w):
            mask=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
        return frame,mask.astype(bool),digest

    def _compare(self,oid,iid):
        prev=super()._compare(oid,iid)
        if prev.get('relation')!='unknown' or not hasattr(self,'_metric_instance_inputs'):return prev
        node=self.instance_store.get(iid)
        row=self.instance_store.get_observation(oid)
        if not node or node.reported or row is None or oid in node.observation_ids:return prev
        review=self._sol_pair_review(oid,iid)
        if not (review and review.get('relation')=='same' and review.get('new_part_bound')
                and review.get('old_evidence')==review.get('new_evidence')=='object'):return prev
        cid=row.candidate_id
        if cid not in self._metric_instance_inputs:return prev
        anchor=self._bind_instance_anchor(cid)
        if anchor is None:return prev
        view=self._rebind_view(cid)
        if not view or view[0].component!=anchor.component or view[0].bundle.step!=anchor.source_step:return prev
        rows=self._metric_node_observations(node)
        # Do not overrule incompatible localized records with an unlocalized one.
        for before in rows:
            a=self._bind_instance_anchor(before.candidate_id)
            if a is not None and (a.component!=anchor.component or not np.linalg.norm(a.point-anchor.point)<=.32):return prev
        for before in reversed(rows):
            source=self._rebind_view(before.candidate_id)
            if not source or view[2]==source[2]:continue
            support=proof(*source[:2],*view[:2])
            if not support:continue
            key=(iid,oid)
            if key not in self._rebind_pending:
                self._rebind_pending[key]=cid
                self._route_log(self._last_observation,'surface_rebind_verified',oid=oid,instance=iid,
                    candidate=cid,original=before.candidate_id,source=anchor.source_step,**support)
            return dict(relation='same',reason='source_bound_visual_and_local_rgbd_agree',surface_support=support)
        return prev

    def _choose_intent(self,obs):
        # An optional exploration scan is stale once a registered object has
        # acquired a usable position. Keep committed translations, collision
        # recovery and all owned approaches intact. Do not bypass live clearance.
        transfer=(self.mode=='explore' and self.target_instance_id is None
                  and self._probe_ready() and not self._last_motion_failed
                  and not self._nav_recovery_queue and not self._explore_recovery_queue
                  and all(x in (2,3,4,5) for x in self._detour_prefix)
                  and any(s.get('bound_revision') and s.get('fresh') and not s['attempts']
                          for s in self._inbox.values()))
        if not transfer:return super()._choose_intent(obs)
        tail=tuple(self._detour_prefix)
        self._probe_recheck_pending=False
        self._detour_prefix.clear()
        try:
            return super()._choose_intent(obs)
        finally:
            if not self._approach:
                self._detour_prefix.extend(tail)
                self._probe_recheck_pending=True
            else:
                self._route_log(obs,'surface_rebind_handoff',instance=self._approach['iid'],
                                retired_turns=len(tail),cancelled_forward_probe=True)

    def _sync_pending(self,obs):
        super()._sync_pending(obs)
        for (iid,oid),cid in list(self._rebind_pending.items()):
            slot=self._inbox.get(iid)
            if slot and oid in slot['rev'] and cid in self._metric_instance_anchors:
                # Only dispatch once the native duplicate resolver actually committed.
                if not slot['attempts']:slot.update(fresh=True,bound_revision=True)
                self._route_log(obs,'surface_rebind_committed',instance=iid,oid=oid,candidate=cid)
                self._rebind_pending.pop((iid,oid))

def install_rebind(agent):
    if not isinstance(agent,SurfaceRebind):
        agent._rebind_pending={}
        agent.__class__=type('SurfaceRebindAgent',(SurfaceRebind,type(agent)),{})
