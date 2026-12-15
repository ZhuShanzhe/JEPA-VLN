"""Keep verified claims across area changes without using evaluation feedback.

The source mask and depth are bound to their own original camera. This
module cannot create an observation, a claim, an identity or a report.
"""
from hashlib import sha256
import cv2
import numpy as np


class Patch:
    """Minimal evidence for the lifetime of one episode, independent of SLAM."""
    def __init__(self, bundle, pose, mask, anchor):
        self.step=bundle.step
        self.hfov=bundle.hfov
        self.mask=mask.copy()
        self.depth=np.where(mask,bundle.metric_depth(),np.nan).astype(np.float32)
        self.rgb=np.where(mask[:,:,None],bundle.rgb,0)
        self.pose=pose.copy()
        self.point=anchor.copy()
        self.component='measured'
        self.bundle=self

    def metric_depth(self):
        return self.depth


def view(bundle,mask,xy,box=None):
    from metric_instance_geometry import target_ray,transform_point
    if bundle is None or not isinstance(mask,np.ndarray) or mask.ndim!=2:
        return
    p=bundle.measured_pose
    if (p is None or p.shape!=(4,4) or not np.isfinite(p).all()
            or mask.shape!=bundle.rgb.shape[:2] or mask.dtype!=np.bool_
            or np.count_nonzero(mask)<24 or xy is None):
        return
    ray=target_ray(bundle,xy,box,mask)
    if ray is None:
        return
    world=transform_point(p,ray)
    if np.isfinite(world).all():
        return Patch(bundle,p,mask,world)


def overlaps(a,b):
    """Both cited pixels, both surfaces and both depth layers must agree."""
    from evidence_rooms import compare_views,shared_surface
    from cross_view_cleanup import footprint,supports
    from metric_instance_geometry import camera_matrix
    from surface_rebind import proof
    if a.step==b.step:
        return
    def data(old):
        return (old.pose,camera_matrix(old.hfov),old.mask,old.depth,old.point)
    facts=compare_views(data(a),data(b))
    if not shared_surface(facts) or not facts['mutual_depth_mask_match']:
        return
    ok=proof(a,a.mask,b,b.mask)
    if ok:
        # Same projected surface colour in at least one direction. An
        # extreme change in image scale can make the reverse sampling sparse.
        visible=[supports(footprint(u,u.mask),v,dict(mask=v.mask))
                 for u,v in ((a,b),(b,a))]
        if not any(visible):
            return
        return dict(gap_m=round(float(np.linalg.norm(a.point-b.point)),4),
                    rgb_pixels=max(e['pixels'] for e in visible if e),
                    support_ab=round(float(ok['forward'][0]),4),
                    support_ba=round(float(ok['reverse'][0]),4))


def current(agent,obs):
    """A room transition must not reset the claim index. An episode reset must."""
    owner=(str(obs.episode_id),id(agent.instance_store))
    if getattr(agent,'_ra_owner',None)!=owner:
        agent._ra_owner=owner
        agent._ra_bank={}
        agent._ra_known={}
    store=agent.instance_store
    for k in list(agent._ra_bank):
        node=store.get(k[0])
        if not node or not node.reported or node.report_claim_id!=k[1]:
            del agent._ra_bank[k]
    return agent._ra_bank


def remember(agent,obs,iid,cid):
    records=current(agent,obs)
    node=agent.instance_store.get(iid)
    if not node or not node.reported or node.report_claim_id is None:
        return
    key=(node.iid,node.report_claim_id)
    if key in records:
        return
    saved=agent._metric_instance_inputs.get(cid)
    if not saved:
        return
    fid,xy,box=saved
    s=agent._surface.get(cid,{})
    step=agent._source_tick(fid)
    row=agent._proposal_queue.get(cid)
    if (not row or row.get('frame_id')!=fid or step is None or not s.get('raw_hash')
            or s.get('fid')!=fid or agent._metric_instance_frame_verified.get(fid)!=(step,s['raw_hash'])
            or not any((o:=agent.instance_store.get_observation(i)) is not None
                       and o.candidate_id==cid and o.frame_id==fid for i in node.observation_ids)):
        return
    v=view(agent._capture_geometry.get(step),s.get('mask'),xy,box)
    if v is None:
        return
    records[key]=(v,row.get('goal_index'),obs.goal_text,cid)
    agent._route_log(obs,'reported_surface_saved',instance=iid,candidate=cid,source_step=step)


def exact_source(agent,fid,raw):
    from frame_binding import same_live_rgb
    if not isinstance(raw,bytes) or not raw:
        return
    step=agent._source_tick(fid)
    if step is None:
        return
    frame=agent._capture_geometry.get(step)
    if frame is None or frame.step!=step:
        return
    bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if bgr is not None and same_live_rgb(bgr[:,:,::-1],frame.rgb):
        return frame


def match(agent,obs,frame,mask,xy,index):
    matches=[]
    v=view(frame,mask,xy)
    if v is None:
        return
    for key,(other,goal,text,cid) in current(agent,obs).items():
        if text!=obs.goal_text or goal!=index:
            continue
        proof=overlaps(other,v)
        if proof:
            matches.append((key,proof))
    if len(matches)==1:
        return matches[0]


def mark(agent,obs,fid,mid,frame,raw,mask,answer,phase):
    key,proof=answer
    token=fid,mid,frame.step,sha256(raw).hexdigest()
    if agent._ra_known.get(token)==key:
        return
    agent._ra_known[token]=key
    item=getattr(agent,'_early_views',{}).get((fid,mid))
    if (item and item.get('digest')==token[-1] and item.get('status')=='waiting'):
        item['status']='covered_by_report'
    # Retire only a ray whose exact source pixel AND depth are already
    # accounted for. Do not touch neighbouring segments or an active goal.
    def covered_hint(ray):
        if ray['stamp']!=frame.step:
            return False
        xy=ray.get('location')
        probe=view(frame,mask,xy)
        return (probe is not None and
                np.linalg.norm(probe.point-agent._ra_bank[key][0].point)<=.32)
    old=getattr(agent,'_va_rays',None)
    if old:
        agent._va_rays=[r for r in old if not covered_hint(r)]
    agent._route_log(obs,'reported_surface_archived',instance=key[0],
                     source_step=frame.step,frame=fid,mask_id=mid,phase=phase,**proof)


def skip_row(agent,obs,row,goal_index):
    from surface_mapper import unpack
    fid,mid=row.get('frame_id'),row.get('mask_id')
    cid=row.get('candidate_id')
    if (not cid or fid is None or mid is None or cid in agent._proposal_queue
            or cid in agent.instance_store._candidate_to_observation
            or not isinstance(row.get('surface_pixels'),dict)):
        return False
    source=agent._cue_frames.get(fid,{})
    if source.get('goal',obs.goal_text)!=obs.goal_text:
        return False
    raw=source.get('rgb')
    frame=exact_source(agent,fid,raw)
    if frame is None:
        return False
    mask=unpack(row)
    answer=match(agent,obs,frame,mask,row.get('pixel_norm'),goal_index)
    if not answer:
        return False
    mark(agent,obs,fid,mid,frame,raw,mask,answer,'before_proposal')
    return True


class ReportArchive:
    def _review_observed_instance(self,obs,plan):
        out=super()._review_observed_instance(obs,plan)
        if out==6:
            remember(self,obs,plan['iid'],plan['cid'])
        return out

    def _report_found(self,instance_id=None):
        out=super()._report_found(instance_id)
        if out==6 and instance_id is not None:
            node=self.instance_store.get(instance_id)
            if node and node.reported and len(node.observation_ids)==1:
                o=self.instance_store.get_observation(node.observation_ids[0])
                if o:
                    remember(self,self._last_observation,instance_id,o.candidate_id)
        return out

    def _register_picked_candidates(self,resp,query,goal_index):
        obs=getattr(self,'_last_observation',None)
        if self._ra_enabled and obs is not None and current(self,obs):
            rows=resp.get('candidates') or []
            keep=[r for r in rows if not skip_row(self,obs,r,goal_index)]
            if len(keep)!=len(rows):
                resp=dict(resp,candidates=keep)
        return super()._register_picked_candidates(resp,query,goal_index)

    def _covered(self,j):
        existing=super()._covered(j)
        if (existing or not self._ra_enabled or j.get('identity') is not None
                or j.get('motion_region_only') or self._linked_instance(j) is not None):
            return existing
        obs=self._last_observation
        if not obs or not current(self,obs):
            return existing
        fid=j.get('frame',j.get('fid'))
        mid=j.get('mask_id',j.get('mid'))
        raw=j.get('orig') or j.get('source')
        if (fid is None or mid is None or not isinstance(raw,bytes) or not raw or
                sha256(raw).hexdigest()!=(j.get('raw_hash') or j.get('digest'))):
            return existing
        key=self._ra_known.get((fid,mid,self._source_tick(fid),sha256(raw).hexdigest()))
        if key in self._ra_bank:
            return (*key,'measured_claim',{})
        if j.get('mask') is None or j.get('xy') is None:
            return existing
        fr=exact_source(self,fid,raw)
        answer=match(self,obs,fr,j['mask'],j['xy'],j.get('goal_index'))
        if answer:
            mark(self,obs,fid,mid,fr,raw,j['mask'],answer,'before_review')
            return (*answer[0],'measured_claim',answer[1])
        return existing


def install(agent,enabled=True):
    if not isinstance(agent,ReportArchive):
        agent.__class__=type('ArchivedClaimAgent',(ReportArchive,type(agent)),{})
    agent._ra_enabled=enabled
    return agent
