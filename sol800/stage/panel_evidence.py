"""Resolve disagreement on object vs support using an independent, depth-checked historical view."""
import numpy as np
from attachment_class import prompt_for,judge
from metric_instance_geometry import camera_coordinates,camera_matrix

def third_view(frames,anchor,now):
    if anchor is None:return
    cur=frames.get(now)
    ref=frames.get(anchor.source_step)
    if cur is None or ref is None or ref.component!=cur.component or anchor.component!=cur.component:return
    best=None
    for step,frame in frames.items():
        if step>=now or step<max(0,now-24) or frame.component!=cur.component:continue
        at=frame.pose[:3,3]
        gap=min(np.linalg.norm(at-position.pose[:3,3]) for position in (cur,ref))
        if not np.isfinite(gap) or gap<.20:continue
        ray=camera_coordinates(frame.pose,anchor.point)
        if not np.isfinite(ray).all() or not .30<ray[2]<=3.20:continue
        bundle=frame.bundle
        x,y=((camera_matrix(bundle.hfov)@ray)[:2]/ray[2]).astype(int)
        rgb=bundle.rgb
        h,w=rgb.shape[:2]
        boundary=min(x,y,w-1-x,h-1-y)
        if boundary<22 or np.array_equal(rgb,cur.bundle.rgb) or np.array_equal(rgb,ref.bundle.rgb):continue
        depth=bundle.metric_depth()[y-10:y+11,x-10:x+11]
        mask=np.isfinite(depth)&(np.abs(depth-ray[2])<.10+.06*ray[2])
        support=int(mask.sum())
        if support<18 or not mask[6:15,6:15].any():continue
        quality=min(gap,.8)+.40*min(support/140.,1)+.45*min(1.,boundary/90.)-.38*ray[2]
        if best is not None and quality<=best[0]:continue
        radius=int(np.clip(98/ray[2],47,93))
        crop=rgb[max(y-radius,0):y+radius,max(x-radius,0):x+radius]
        best=(quality,step,rgb,crop,support,float(gap),[int(x),int(y)])
    return best

def qualifies(answer,text,cat):
    return (judge(answer,text,cat)=='confirmed' and answer.get('same_instance') is True
            and answer.get('resolves_support') is True and bool(str(answer.get('support') or '').strip()))

def combined_views(vlm,images):
    """Pass three unmarked RGB pairs within the base client's four-image limit."""
    import cv2
    if tuple(k for k,_ in images)!=('registered_source','registered_object','current_view','current_region','independent_view','independent_region'):
        return []
    def rgb(raw):
        view=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        return None if view is None else cv2.cvtColor(view,cv2.COLOR_BGR2RGB)
    result=[]
    for name,i in [('registration_pair',0),('current_pair',2),('independent_pair',4)]:
        full,detail=rgb(images[i][1]),rgb(images[i+1][1])
        if full is None or detail is None:return []
        height,width=full.shape[:2]
        h,w=detail.shape[:2]
        factor=min(height/h,width/w)
        crop=cv2.resize(detail,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_LINEAR)
        pair=np.full((height,width*2+12,3),125,np.uint8)
        pair[:,:width]=full
        x=width+12+(width-crop.shape[1])//2;y=(height-crop.shape[0])//2
        pair[y:y+crop.shape[0],x:x+crop.shape[1]]=crop
        result.append((name,vlm.encode_rgb(pair)))
    parts=vlm._image_parts(result)
    if [k for k,_,_ in parts]!=[k for k,_ in result]:return []
    return result

def review_prompt(text,cat):
    return (prompt_for(text,cat)+' Three panels, each with a full frame on the left and an enlarged unmarked crop '
            'from that same frame on the right. Panel 1 is the registered view with the selected object. '
            'Panel 2 is the current scene and a region surrounding the object. Panel 3 is an independent camera '
            'position and a region centered on the projected object. The projected center is an estimate, not a '
            'segmentation. Use landmarks and boundaries to exclude adjacent lookalikes. Return boolean same_instance '
            'for the same individual in all three panels and boolean resolves_support for whether the extra view '
            'distinguishes the object from its support. If either is unclear, do not confirm.')

class SupportReview:
    def _ask_observed_report(self,obs,evidence):
        self._att_cid=evidence.get('cid')
        try:return super()._ask_observed_report(obs,evidence)
        finally:self._att_cid=None

    def _independent_class_review(self,obs,node,images,cat,res,appearance):
        if (not isinstance(res,dict) or res.get('distinct_object_visible') is not True
            or not res.get('support') or not res.get('physical_type')):return res,appearance
        cid=getattr(self,'_att_cid',None)
        anchor=self._metric_instance_anchors.get(cid)
        choice=third_view(self._metric_instance_camera.frames,anchor,int(obs.step_count))
        if choice is None:
            self._route_log(obs,'object_support_review_skipped',instance=node.iid,reason='no_independent_aligned_frame')
            return res,appearance
        _,step,rgb,crop,support,gap,center=choice
        prompt=review_prompt(obs.goal_text,cat)
        views=combined_views(self.vlm,list(images)+[('independent_view',self.vlm.encode_rgb(rgb)),('independent_region',self.vlm.encode_rgb(crop))])
        if len(views)!=3:
            self._route_log(obs,'object_support_review_skipped',instance=node.iid,reason='incomplete_visual_packet')
            return res,appearance
        self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),event='object_support_review')
        other=self.vlm.chat_json(prompt,views,trace_kind='object_support_review')
        ok=qualifies(other,obs.goal_text,cat)
        from object_boundary import boundary
        supported=boundary(other)=="supported"
        if not ok and supported and hasattr(self,'_judge_disagreement'):
            ok=self._judge_disagreement(obs,node,cat,res,other,cid,anchor,support,gap)
        self._route_log(obs,'object_support_review',instance=node.iid,original=res,verdict=other if isinstance(other,dict) else {},
                        resolved=bool(ok),prior_view=int(step),depth_support=support,projected_center=center,gap_m=round(gap,3))
        if ok:return other,'confirmed'
        return res,appearance

def install_support(agent):
    if isinstance(agent,SupportReview):return
    from fast_votes import install
    install()
    agent.__class__=type('AdditionalViewAgent',(SupportReview,type(agent)),{})
