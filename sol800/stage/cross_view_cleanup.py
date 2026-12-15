"""Retire redundant camera work without changing detections, claims or scoring."""
from collections import OrderedDict
from hashlib import sha256
import cv2
import numpy as np
from metric_instance_geometry import camera_matrix

OPEN = ('waiting','unmapped','remembered')
CLOSED = 'covered_by_report'

def footprint(frame,mask):
    """Back-project measured pixels of a reviewed SAM surface, never a box."""
    if frame is None or not isinstance(mask,np.ndarray) or mask.dtype!=bool:return
    dep=frame.bundle.metric_depth()
    if mask.shape!=dep.shape or not np.isfinite(frame.pose).all():return
    yy,xx=np.nonzero(mask & np.isfinite(dep) & (dep>.08) & (dep<9.95))
    if len(yy)<24:return
    if len(yy)>8192:
        pick=np.linspace(0,len(yy)-1,8192,dtype=int)
        yy,xx=yy[pick],xx[pick]
    d=dep[yy,xx]
    # Reject obvious background leakage at a foreground contour.
    med=np.median(d)
    ok=np.abs(d-med)<=max(.25,3*np.median(np.abs(d-med)))
    if ok.mean()<.60 or ok.sum()<24:return
    yy,xx,d=yy[ok],xx[ok],d[ok]
    xyz=(np.c_[xx+.5,yy+.5,np.ones(len(d))]@np.linalg.inv(camera_matrix(frame.bundle.hfov)).T)*d[:,None]
    return frame.component,xyz@frame.pose[:3,:3].T+frame.pose[:3,3],frame.bundle.rgb[yy,xx].copy()

def supports(cloud,frame,job):
    """Test the particular cue in its own frame. Range, colour and centre must agree."""
    if not cloud or frame is None or cloud[0]!=frame.component:return
    mask=job.get('mask')
    if job.get('motion_region_only'):return
    h,w=frame.bundle.rgb.shape[:2]
    if mask is not None:
        if not isinstance(mask,np.ndarray) or mask.dtype!=bool or mask.shape!=(h,w):return
        x,y,bw,bh=cv2.boundingRect(mask.view(np.uint8))
        box=np.array([x,y,x+bw,y+bh],float)
    else:
        if job.get('mask_id',job.get('mid')) is not None:return
        box=np.asarray(job.get('box'),float)
        if box.shape!=(4,) or np.any(box<0) or np.any(box>1):return
        box=box*[w,h,w,h]
        # A frame-clipped box can be the visible tip of a different object.
        # Wait for its actual segmentation instead of cancelling the relook.
        if min(box[0],box[1],w-box[2],h-box[3])<1:return
    size=box[2:]-box[:2]
    if not np.isfinite(box).all() or min(size)<4:return
    q=(cloud[1]-frame.pose[:3,3])@frame.pose[:3,:3]
    ok=np.isfinite(q).all(axis=1)&(q[:,2]>.08)
    if ok.sum()<24:return
    p=q[ok]
    uv=(p@camera_matrix(frame.bundle.hfov).T)[:,:2]/p[:,2,None]
    inside=((uv>=box[:2])&(uv<box[2:])).all(axis=1)
    if inside.sum()<24:return
    idx=np.flatnonzero(inside)
    x,y=np.floor(uv[idx]).astype(int).T
    if mask is not None:idx=idx[mask[y,x]]
    # A big region can include a small, valid neighbouring surface. Require
    # agreement in both directions: enough of the reported surface must land on
    # the old cue AND enough distinct pixels of the cue must match. Count
    # projected source samples before merging pixels to allow scale changes.
    if len(idx)<max(24,.23*len(q)):return
    zs=p[idx,2]
    xs,ys=np.floor(uv[idx]).astype(int).T
    depth=frame.bundle.metric_depth()
    sample_ok=(np.abs(depth[ys,xs]-zs)<=np.maximum(.05,.035*zs))&(
        np.abs(frame.bundle.rgb[ys,xs].astype(float)-cloud[2][ok][idx]).mean(axis=1)<=36.)
    if sample_ok.sum()<.23*len(q):return
    # A distant surface cannot manufacture support by collapsing onto one pixel.
    pix=np.floor(uv[idx]).astype(int)
    _,first=np.unique(pix[:,1]*w+pix[:,0],return_index=True)
    idx=idx[first]
    if len(idx)<24:return
    x,y=pix[first].T
    good=sample_ok[first]
    if good.sum()<24 or good.mean()<.60:return
    norm=(uv[idx[good]]-box[:2])/size
    if mask is None:
        # A few corner hits on a neighbouring object are insufficient.
        centre=np.max(np.abs(norm-.5),axis=1)<.12
        if centre.sum()<6 or min(np.ptp(norm,axis=0))<.42:return
        if good.sum()<.07*np.prod(size):return
    elif good.sum()<.23*np.count_nonzero(mask):return
    return dict(pixels=int(good.sum()),fraction=round(float(good.mean()),3),
                source_coverage=round(float(sample_ok.sum()/len(q)),3))

def key_of(j):
    fid=j.get('frame',j.get('fid'))
    mid=j.get('mask_id',j.get('mid'))
    box=tuple(j.get('box')) if j.get('box') is not None else ()
    return (fid,mid,j.get('raw_hash') or j.get('digest'),j.get('cid'),box)

class CrossViewCleanup:
    def _priority_reset(self,obs):
        super()._priority_reset(obs)
        if getattr(self,'_sweep_owner',None)==self._priority_key:return
        self._sweep_owner=self._priority_key
        self._reported_surfaces={}
        self._sweep_cache=OrderedDict()
        self._sweep_signature=None
        self._sweep_log=set()

    def _cue_source(self,j):
        fid=j.get('frame',j.get('fid'))
        step=self._geometry_frame_steps.get(fid)
        if step is None:step=getattr(self,'_cue_frames',{}).get(fid,{}).get('step')
        return self._metric_instance_camera.frames.get(step)

    def _verified_cue_frame(self,j,frame):
        from frame_binding import same_live_rgb
        raw=j.get('orig')
        if raw is None:raw=j.get('source')
        digest=j.get('raw_hash') or j.get('digest')
        if not digest and j.get('cid') is not None:
            src=getattr(self,'_surface',{}).get(j['cid'],{})
            if src.get('fid')==j.get('frame',j.get('fid')):digest=src.get('raw_hash')
        if not isinstance(raw,bytes) or not raw or sha256(raw).hexdigest()!=digest:return False
        bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        return bgr is not None and same_live_rgb(bgr[:,:,::-1],frame.bundle.rgb)

    def _review_observed_instance(self,obs,plan):
        result=super()._review_observed_instance(obs,plan)
        if result!=6:return result
        node=self.instance_store.get(plan['iid'])
        if node is not None and node.reported and node.report_claim_id is not None:
            cid=plan['cid']
            surf=self._surface.get(cid,{})
            anchor=self._metric_instance_anchors.get(cid)
            if (anchor is not None and surf.get('raw_hash') and
                self._metric_instance_frame_verified.get(surf.get('fid'))==(anchor.source_step,surf['raw_hash'])):
                cloud=footprint(self._metric_instance_camera.frames.get(anchor.source_step),surf.get('mask'))
                if cloud:
                    self._reported_surfaces[node.report_claim_id]=(node.iid,cid,cloud)
            self._sweep(obs,'verified_report',force=True)
        return result

    def _report_found(self,instance_id=None):
        result=super()._report_found(instance_id)
        if result==6:self._sweep(self._last_observation,'native_claim',force=True)
        return result

    def _covered(self,j):
        if j.get('identity') is not None or j.get('motion_region_only'):return False
        if j.get('status')==CLOSED:return True
        node=self._linked_instance(j)
        if node is not None:
            if not node.reported or node.report_claim_id is None:return False
            return (node.iid,node.report_claim_id,'linked',{})
        if not self._reported_surfaces:return False
        fr=self._cue_source(j)
        if fr is None:return False
        active=tuple(k for k,(iid,_,_) in self._reported_surfaces.items()
                     if (n:=self.instance_store.get(iid)) is not None and n.reported and n.report_claim_id==k)
        if not active:return False
        key=(key_of(j),fr.bundle.step,fr.component,id(fr),id(j.get('mask')),id(j.get('orig',j.get('source'))),active)
        if key in self._sweep_cache:return self._sweep_cache[key]
        matches=[]
        if self._verified_cue_frame(j,fr):
            for claim,(iid,cid,surface) in self._reported_surfaces.items():
                owner=self.instance_store.get(iid)
                if not owner or not owner.reported or owner.report_claim_id!=claim:continue
                match=supports(surface,fr,j)
                if match:matches.append((iid,claim,'projected_surface',match))
        found=matches[0] if len(matches)==1 else False
        self._sweep_cache[key]=found
        if len(self._sweep_cache)>512:self._sweep_cache.popitem(last=False)
        return found

    def _retire(self,obs,j,why):
        match=self._covered(j)
        if not match:return False
        if match is True:return True
        iid,claim,kind,stats=match
        if j.get('status') in OPEN:j['status']=CLOSED
        label=(key_of(j),claim)
        if label not in self._sweep_log:
            self._sweep_log.add(label)
            self._route_log(obs,'relook_retired',trigger=why,instance=iid,claim=claim,
                frame=label[0][0],mask_id=label[0][1],basis=kind,**stats)
        return True

    def _sweep(self,obs,why,force=False):
        if not hasattr(self,'_reported_surfaces'):return
        claims=tuple((n.iid,n.report_claim_id) for n in self.instance_store.nodes if n.reported)
        if not claims:return
        pools=[getattr(self,k,{}) for k in ('_hint_jobs','_retained','_early_views')]
        parked=getattr(self,'_parked_geometry',{})
        rev=getattr(self.client,'last_frame_snapshot_revision',None) or {}
        sig=(claims,tuple(self._reported_surfaces),rev.get('num_submaps'),rev.get('num_loop_closures'),
             len(self._geometry_frame_steps),tuple((id(j),id(j.get('mask')),j.get('status')) for p in pools
             for j in p.values() if j.get('status') in OPEN),tuple((g,id(r['job'])) for g,r in parked.items()))
        if not force and sig==self._sweep_signature:return
        self._sweep_signature=sig
        for pool in pools:
            for j in list(pool.values()):
                if j.get('status') in OPEN:self._retire(obs,j,why)
        for group,row in list(parked.items()):
            if self._retire(obs,row['job'],why):
                parked.pop(group,None)
        # Do not close a shared group or mutate a proposal, an instance or its claim.
        # Running leases are released through their normal completion callback.

    def _process_queued_picks(self):
        out=super()._process_queued_picks()
        self._sweep(self._last_observation,'queue_or_map_update')
        return out

    def _available_review_sources(self,obs):
        self._sweep(obs,'before_dispatch')
        return [j for j in super()._available_review_sources(obs) if not self._retire(obs,j,'before_dispatch')]

    def _select_relook(self,obs,jobs):
        return super()._select_relook(obs,[j for j in jobs if not self._retire(obs,j,'before_budget')])

    def _can_relook(self,obs,job,*,continuing=False):
        if self._retire(obs,job,'before_motion'):return False
        return super()._can_relook(obs,job,continuing=continuing)

    def _retain_is_open(self,job):
        return job.get('status')!=CLOSED and super()._retain_is_open(job)
