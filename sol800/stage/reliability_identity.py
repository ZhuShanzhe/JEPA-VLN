"""Use source-bound Sol identity verdicts alongside mapped instance evidence."""

from hashlib import sha256
import json

import cv2
import numpy as np


def pixel_inside(mask,xy):
    if not isinstance(xy,list) or len(xy)!=2 or not all(type(v) in (int,float) and 0<=v<1000 for v in xy):
        return False
    h,w=mask.shape
    x,y=int(xy[0]*w/1000),int(xy[1]*h/1000)
    return bool(mask[y,x])


def selected_source(agent,observation):
    entry=agent._surface.get(observation.candidate_id,{})
    mask=entry.get("mask")
    if (entry.get("fid")!=observation.frame_id or not isinstance(mask,np.ndarray)
            or mask.ndim!=2 or mask.dtype!=bool or not mask.any()):
        return None
    hdr,raw=agent.client.get_frame_image(observation.frame_id)
    if (not hdr.get("found") or hdr.get("frame_id",observation.frame_id)!=observation.frame_id
            or not raw or sha256(raw).hexdigest()!=entry.get("raw_hash")):
        return None
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    if image is None or image.shape[:2]!=mask.shape:
        return None
    from surface_agent import panel_pair
    ys,xs=np.nonzero(mask)
    h,w=mask.shape
    pad=max(10,int(.12*max(np.ptp(ys),np.ptp(xs))))
    rect=(max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),
          min(w,int(xs.max())+pad+1),min(h,int(ys.max())+pad+1))
    return dict(observation=observation,raw=raw,panel=panel_pair(image,mask,rect),
                mask=mask,entry=entry)


def source_extent(source,geometry,rotation,scale,stride):
    if geometry is None or scale is None or rotation is None:
        return None
    interior=cv2.erode(source["mask"].astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    samples=interior[::stride,::stride].astype(bool)
    grid=geometry["grid"]
    if grid.shape[:2]!=samples.shape:
        return None
    points=grid[samples]
    finite=points[np.isfinite(points).all(1)]
    if len(finite)<15 or len(finite)<.4*len(points):
        return None
    aligned=finite@np.asarray(rotation).T*float(scale)
    if not np.isfinite(aligned).all():
        return None
    return np.quantile(aligned,[.10,.50,.90],axis=0)


def geometry_features(old,new,point_estimates):
    point_estimates=np.asarray(point_estimates,dtype=float)
    values=dict(bound_extents=False)
    if point_estimates.shape==(3,) and np.isfinite(point_estimates).all():
        values.update(estimate_horizontal_m=round(float(np.linalg.norm(point_estimates[:2])),3),
                      estimate_vertical_m=round(float(abs(point_estimates[2])),3))
    if old is None or new is None:
        return values
    separation=np.maximum(0.,np.maximum(old[0]-new[2],new[0]-old[2]))
    difference=new[1]-old[1]
    size=np.maximum(old[2]-old[0],new[2]-new[0])
    values.update(bound_extents=True,horizontal_center_m=round(float(np.linalg.norm(difference[:2])),3),
                  vertical_center_m=round(float(abs(difference[2])),3),
                  horizontal_gap_m=round(float(np.linalg.norm(separation[:2])),3),
                  vertical_gap_m=round(float(separation[2]),3),
                  horizontal_extent_m=round(float(np.linalg.norm(size[:2])),3),
                  vertical_extent_m=round(float(size[2]),3))
    return values


def canonical_review(answer,mask):
    if not isinstance(answer,dict) or answer.get("relation") not in ("same","distinct","uncertain"):
        return None
    visual=str(answer.get("new_part") or "").strip()[:220]
    conflict=str(answer.get("difference") or "").strip()[:280]
    return dict(old_evidence=answer.get("old_evidence"),new_evidence=answer.get("new_evidence"),
                extent=answer.get("extent"),axis=answer.get("axis"),old_support=answer.get("old_support"),
                new_support=answer.get("new_support"),relation=answer["relation"],difference=conflict,
                distinct_storeys=answer.get("distinct_storeys") is True,
                old_part=str(answer.get("old_part") or "").strip()[:220],new_part=visual,
                new_part_bound=bool(visual and pixel_inside(mask,answer.get("new_part_xy"))))


class ReliabilityIdentity:
    def _reliability_state(self):
        if getattr(self,"_reliability_session",None) is not self._proposal_queue:
            self._reliability_session=self._proposal_queue
            self._pair_reviews={}

    def _scope(self,oid,iid):
        node=self.instance_store.get(iid)
        new=self.instance_store.get_observation(oid)
        if node is None or new is None or not node.observation_ids:
            return None
        anchors=tuple(node.observation_ids)
        old=self.instance_store.get_observation(anchors[0])
        if old is None:
            return None
        sources=(self._surface.get(item.candidate_id,{}) for item in (new,old))
        source_keys=tuple((entry.get("fid"),entry.get("mid"),entry.get("raw_hash")) for entry in sources)
        return node,new,old,(oid,iid,anchors,source_keys)

    def _review_pair(self,obs,job,oid,iid):
        self._reliability_state()
        scoped=self._scope(oid,iid)
        if scoped is None:
            return
        node,new,old,key=scoped
        if self._pair_reviews.get(key) is not None:
            return
        n,o=selected_source(self,new),selected_source(self,old)
        if n is None or o is None or n["panel"] is None or o["panel"] is None:
            return
        from consistent_dispatch_agent import _geometry
        scale=self._metric_scale_value()
        rotation=self.align_R
        ne=source_extent(n,_geometry._frame_geometry(self,new.frame_id,n["entry"]),rotation,scale,_geometry.STRIDE)
        oe=source_extent(o,_geometry._frame_geometry(self,old.frame_id,o["entry"]),rotation,scale,_geometry.STRIDE)
        estimated=(np.asarray(node.point)-np.asarray(new.point))*float(scale) if scale is not None else []
        features=geometry_features(oe,ne,estimated)
        prompt=(f"Task: {job['goal']}. Compare the exact OLD and NEW SAM selections. Each original RGB "
            "is followed by a panel with ONLY the selected RGB on the left and its excluded context on the right. "
            "Judge evidence ownership independently. An illuminated patch, reflection, shadow or adjacent surface "
            "with no visible owned physical part is surface_only; if uncertain, say uncertain. A compact object "
            "may require horizontal and vertical separation. Tall objects and large planar objects (e.g. doors) "
            "can show different parts at different heights; prefer consistent placement, mounting, wall/room or "
            "other task-appropriate physical cues. Horizontal proximity alone never means same. Estimates by "
            "stored point are approximate; only bound extent gaps have aligned mask support. State whether a "
            "concrete contradiction or separate placement makes these distinct even without direct overlap. "
            "Do not infer identity from object category alone. For the NEW selection give one diagnostic pixel "
            "inside its mask in coordinates 0–1000 of the entire NEW original. Consider task attributes. "
            "Use distinct_storeys=true only when specific scene evidence distinguishes the two floors. "
            f"Geometry: {json.dumps(features)}. Return JSON "
            '{"old_evidence":"object|surface_only|uncertain","new_evidence":"object|surface_only|uncertain",'
            '"relation":"same|distinct|uncertain","extent":"compact|vertical_large|planar_large|uncertain",'
            '"axis":"horizontal|vertical|both|support_surface|appearance|uncertain",'
            '"old_support":"floor|ceiling|wall|surface|freestanding|unknown",'
            '"new_support":"floor|ceiling|wall|surface|freestanding|unknown",'
            '"distinct_storeys":false,'
            '"old_part":"owned part or empty","new_part":"owned physical part",'
            '"new_part_xy":[x,y],"difference":"specific visible conflict or distinguishing structure"}.')
        if getattr(self,"_er_on",False):
            features=self._er_pair(obs,o,n,oid,iid)
            prompt=prompt[:prompt.index(" Estimates by stored point")] + (
                " A short baseline or a clipped mask is not evidence of different objects. "
                "Use support landmarks and the source-bound sensor observations. "
                "Mutual or joint depth-mask agreement means a common 3D surface projects inside both selections "
                "with matching depth. Prefer same in that case unless separate physical objects are visible. "
                "Point distances alone cannot separate large or partial objects. Missing geometry is unknown. "
                "Require visible separate structure or reliable disjoint placement for distinct, otherwise use uncertain. "
                "Give a diagnostic NEW pixel inside its mask on the full 0-1000 image. "
                "Use distinct_storeys only for visible different floors. Geometry: "+json.dumps(features)+
                ". Return JSON "+prompt.split(". Return JSON ")[-1])
        decision=self._chat(obs,job,"instance_reliability_review",prompt,
                   [("old_original_rgb",o["raw"]),("old_selected_context",o["panel"]),
                    ("new_original_rgb",n["raw"]),("new_selected_context",n["panel"])])
        review=canonical_review(decision,n["mask"])
        self._pair_reviews[key]=review
        reason="sol_source_pair_distinct" if review and review["relation"]=="distinct" else None
        self._route_log(obs,"instance_evidence_recheck",oid=oid,iid=iid,old_frame=old.frame_id,
            new_frame=new.frame_id,reported=bool(node.reported),geometry=features,assessment=review,
            distinct_certificate=reason)

    def _sol_pair_review(self,oid,iid):
        self._reliability_state()
        scoped=self._scope(oid,iid)
        return self._pair_reviews.get(scoped[-1]) if scoped is not None else None

    def _request(self,obs,job,prompt,images):
        if job.get("phase")=="identity":
            oid=job["oid"]
            neighbors=self._dup_ledger.get(oid,{}).get("neighbors",[])
            for neighbor in neighbors:
                self._review_pair(obs,job,oid,neighbor["instance_id"])
            if not self._valid(obs,job):
                self._done(obs,job,"native_state_changed_before_commit")
                return None
            ids=[n["instance_id"] for n in self._dup_ledger.get(oid,{}).get("neighbors",[])]
            reviews={iid:self._sol_pair_review(oid,iid) for iid in ids}
            distinct=[iid for iid,review in reviews.items() if review and review["relation"]=="distinct"]
            local_matches=[iid for iid,review in reviews.items()
                           if review and review["relation"]=="same" and
                           self._compare(oid,iid).get("reason")=="source_bound_visual_and_local_rgbd_agree"]
            if len(local_matches)==1 and len(distinct)==len(ids)-1:
                iid=local_matches[0]
                self._route_log(obs,"local_rgbd_duplicate_resolved",oid=oid,cid=job["cid"],
                                instance=iid,distinct_neighbors=distinct)
                return dict(name="resolve_duplicate",observation_id=oid,
                            decision="DUPLICATE",duplicate_of=iid)
            if reviews and len(distinct)==len(ids):
                self._route_log(obs,"sol_identity_resolved",oid=oid,cid=job["cid"],distinct_neighbors=distinct)
                return dict(name="resolve_duplicate",observation_id=oid,decision="NEW")
            if distinct:
                prompt+=f" Sol already distinguished these exact source pairs: {distinct}. Do not reconsider those pairs."
        return super()._request(obs,job,prompt,images)

    def _compare(self,oid,iid):
        review=self._sol_pair_review(oid,iid)
        if review and review["relation"]=="distinct":
            return dict(relation="distinct",reason="sol_source_pair_distinct",
                        old_evidence_status=review["old_evidence"])
        return super()._compare(oid,iid)


def activate_identity(agent):
    old=type(agent)
    agent.__class__=type("ReliableInstanceSolAgent",(ReliabilityIdentity,old),{})

