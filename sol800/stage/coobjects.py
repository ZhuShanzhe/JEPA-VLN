"""Keep disjoint companions from the same RGB independently reviewable.
No class or instance ID is preselected. A nomination is never a registration.
"""
import cv2
import numpy as np
from hashlib import sha256
from evidence_vote import EpisodeVotes

def usable(b):
    return (isinstance(b,(tuple,list)) and len(b)==4 and all(type(v) in (int,float) and 0<=v<=1000 for v in b)
            and min(b[2]-b[0],b[3]-b[1])>=5)

def overlap(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]))
    h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/max(1.,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))

def separate(a,others):
    return usable(a) and all(overlap(a,b)<.18 for b in others)

def local_hint_rows(pool,fid,raw,selected):
    out=[]
    for j in pool:
        if (j.get('frame')!=fid or j.get('intake')!='sol_without_sam' or
            j.get('status') in ('archived_area','retired','registered','rejected','closed') or
            not j.get('cue') or j.get('orig')!=raw or not j.get('box')):continue
        box=[round(1000*q,1) for q in j['box']]
        if not separate(box,selected+[q['box'] for q in out]):continue
        out.append(dict(box=box,cue=str(j['cue'])[:170]))
    return out[:2]

def frame_crop(rgb,rect,scale):
    h,w=rgb.shape[:2]
    l,t,r,b=np.array(rect)*np.array([w,h,w,h])/1000
    p=max(8,max(r-l,b-t)*scale)
    x0,y0=max(0,int(l-p)),max(0,int(t-p))
    x1,y1=min(w,int(r+p+1)),min(h,int(b+p+1))
    if x1-x0<2 or y1-y0<2:return
    crop=rgb[y0:y1,x0:x1]
    ratio=min(5.,512/max(crop.shape[:2]))
    return cv2.resize(crop,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_LINEAR)

def pointer(answer,box,primary):
    if not isinstance(answer,dict) or not all(answer.get(k) is True for k in
        ('different_from_all_selected','diagnostic','crop_matches_original','no_suitable_mask')):return
    xy=answer.get('xy')
    if not (isinstance(xy,list) and len(xy)==2 and all(type(v) in (float,int) and 0<=v<1000 for v in xy)):return
    x,y=xy
    if not (box[0]-3<=x<box[2]+3 and box[1]-3<=y<box[3]+3):return
    if any(b[0]<=x<b[2] and b[1]<=y<b[3] for b in primary):return
    return xy

def ownership(a):
    return (isinstance(a,dict) and all(a.get(k) is True for k in ('distinct_instance','selected_pixels','diagnostic'))
            and str(a.get('visible_part') or '').strip()!='')

def decode(raw):
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    return None if image is None else cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

class CoObjects(EpisodeVotes):
    def _review_source(self,obs,job):
        super()._review_source(obs,job)
        if (job.get('phase')!='pick' or not job.get('groups') or job.get('cids') or job.get('companion_checked')
            or job.get('step',-1)<getattr(self,'_area_cut',-1) or getattr(obs,'goal_type',None)=='image'
            or self._goal_images_payload() or not job.get('rgb') or job.get('goal')!=obs.goal_text):return
        job['companion_checked']=True
        fid=job['fid'];raw=job['rgb'];digest=sha256(raw).hexdigest()
        if getattr(self,'_companion_owner',None) is not self._proposal_queue:
            self._companion_owner=self._proposal_queue
            self._companion_seen=set()
        if len(self._companion_seen)>=12 or (job['goal'],digest) in self._companion_seen:return
        prior=list(self._hint_pool().values())
        if not any(x.get('frame')==fid and x.get('intake')=='sol_without_sam' for x in prior):return
        groups=job['groups']
        ids=[k for index,keys in groups for k in keys]
        if len(groups)!=1 or groups[0][0] is not None or not ids:return
        meta,overlay=self.client.som_segment(fid)
        if not overlay or meta.get('frame_id')!=fid or sha256(overlay).hexdigest()!=job.get('selected_overlay_hash'):return
        boxes={m['mask_id']:m.get('bbox') for m in meta.get('masks',[])}
        if not all(usable(boxes.get(k)) for k in ids):return
        originals=[boxes[k] for k in ids]
        candidates=local_hint_rows(prior,fid,raw,originals)
        if not candidates:return
        header,saved=self.client.get_frame_image(fid)
        if not header.get('found') or header.get('frame_id')!=fid or saved!=raw:return
        image=decode(raw)
        if image is None:return
        self._companion_seen.add((job['goal'],digest))
        self._route_log(obs,'companions_considered',frame=fid,source_step=job['step'],primary=ids.copy(),count=len(candidates))
        def note(outcome,**fields):
            self._route_log(obs,'companion_resolution',frame=fid,source_step=job['step'],outcome=outcome,**fields)
        def ask(kind,text,items):
            if len(self.vlm._image_parts(items))!=len(items):return
            return self._chat(obs,job,kind,text,items)
        accepted=[]
        for proposal in candidates:
            box=proposal['box']
            if not separate(box,originals):continue
            patch=frame_crop(image,box,.8)
            if patch is None:continue
            prompt=(f'Task: {obs.goal_text}. The original scene, a magnification around {box} (full frame 0-1000), '
              f'and a numbered segmentation are supplied. Already selected regions {ids} at {originals} must remain '
              'separate. Check the OTHER potential item at the center of the magnification. Is it a separate physical '
              'instance of the requested type, rather than a second part of one object, decoration, reflection or glare? '
              'Answer two separate comparisons. (1) crop_matches_original: does the object in the magnification '
              'correspond to the object at the given box on the original frame? (2) different_from_all_selected: '
              'is that object physically distinct from every already selected region? A valid additional object '
              'requires BOTH booleans true. diagnostic means that the proposed pixels themselves show the requested '
              'kind of object. Only if no numbered region isolates its diagnostic surface, give a pixel well within '
              'it on the FULL ORIGINAL frame, coordinates 0-1000. Return JSON with booleans crop_matches_original, '
              'different_from_all_selected, diagnostic, no_suitable_mask, xy [x,y] or null, and reason.')
            result=ask('companion_point',prompt,[('original',raw),('nearby_crop',self.vlm.encode_rgb(patch)),('numbered',overlay)])
            xy=pointer(result,box,originals)
            if not xy:
                note('not_separable',box=box,verdict=result);continue
            note('pointer_verified',box=box,xy=xy,verdict=result)
            # Bridge's "same_object" compares the reference and the crop, never adjacent selections.
            bridge=dict(same_object=result['crop_matches_original'],diagnostic=result['diagnostic'],
                        no_suitable_mask=result['no_suitable_mask'],xy=xy)
            msg=dict(cmd='review_point',frame_id=fid,rgb_hash=digest,overlay_hash=sha256(overlay).hexdigest(),
                     proposal=bridge,companion_ids=list(ids))
            preview,cut=self.client._request(msg)
            if not preview.get('found') or not cut:
                note(preview.get('reason','no_mask'),box=box);continue
            rect=preview.get('companion_bounds')
            if not separate(rect,originals) or overlap(rect,box)<.35 or preview.get('overlap',1)>.10:
                note('unowned_or_overlapping',box=box,rect=rect);continue
            surface=decode(cut)
            if surface is None:continue
            focus=frame_crop(surface,rect,.32)
            if focus is None:continue
            prompt=(f'Task: {obs.goal_text}. Check ONE proposed region at {rect} on the 0-1000 image. The first '
                    f'view is unmarked. The second shows the contextual crop. The third contains only actual SAM '
                    f'pixels on neutral gray. Already chosen objects at {originals} must not be counted again. '
                    'Are the isolated pixels diagnostic of a distinct additional object? Reject pieces of the same '
                    'assembly, e.g. multiple parts with a common housing, background or reflection. Return JSON '
                    'with booleans selected_pixels, diagnostic, distinct_instance, visible_part (text), reason.')
            vote=ask('companion_ownership',prompt,[('original',raw),('context',self.vlm.encode_rgb(patch)),
                        ('isolated',self.vlm.encode_rgb(focus))])
            if not ownership(vote):
                note('unconfirmed_ownership',box=box,verdict=vote);continue
            out,_=self.client._request(dict(msg,commit=preview['token']))
            mid=out.get('mask_id')
            if not out.get('found') or type(mid) is not int or mid in boxes:
                note('proposal_changed',box=box);continue
            newmeta,fresh=self.client.som_segment(fid)
            rows={m['mask_id']:m.get('bbox') for m in newmeta.get('masks',[])}
            if (newmeta.get('frame_id')!=fid or not fresh or fresh==overlay or mid not in rows
                or any(rows.get(k)!=boxes[k] for k in ids) or not usable(rows[mid])):
                note('menu_changed');break
            overlay=fresh;boxes=rows;job['selected_overlay_hash']=sha256(fresh).hexdigest()
            # A committed SAM overlay is only a menu. Require Sol to pick the added mask explicitly.
            prompt=(f'Task: {obs.goal_text}. Which, if any, of the newly offered regions [{mid}] depicts '
                    f'a distinct requested object in addition to regions {ids}? Use the original frame and the refreshed '
                    'SAM overlay. An uncertain or duplicate region must be declined. Return JSON with selected_ids '
                    '(list of integers, empty when unsupported) and reason.')
            selected=ask('companion_select',prompt,[('original',raw),('numbered',fresh),('isolated',self.vlm.encode_rgb(focus))])
            if not isinstance(selected,dict) or selected.get('selected_ids')!=[mid] or type(selected['selected_ids'][0]) is not int:
                note('not_selected',mask_id=mid,verdict=selected);continue
            if getattr(self,'_point_owner',None) is not self._proposal_queue:
                self._point_owner=self._proposal_queue;self._point_seen=set();self._point_coordinates={}
            self._point_coordinates[(fid,mid)]=dict(xy=xy,digest=digest)
            ids.append(mid);originals.append(rows[mid]);accepted.append(mid)
            note('queued_separately',mask_id=mid,rect=rows[mid],xy=xy,box=box)
        if accepted:
            # Keep the original ordering. The native pick, appearance, geometry, identity,
            # observed-view and official reporting pipeline must approve each item.
            job['groups']=[(None,ids)]
            job['companion_ids']=accepted

def install_coobjects(agent):
    if not isinstance(agent,CoObjects):
        agent.__class__=type('IndependentObjectsAgent',(CoObjects,type(agent)),{})
