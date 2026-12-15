"""Treat a point as a prompt, never as an instance observation."""
from hashlib import sha256
from point_bridge import point_ok, propose, validate

def supplement(client,ask,goal,reference,source,overlay,fid,clue,location,log):
    meta,raw=client.get_frame_image(fid)
    if not meta.get('found') or meta.get('frame_id')!=fid or raw!=source or not overlay or source==reference:
        log('frame_mismatch');return
    proposal=propose(ask,goal,reference,source,overlay,clue,location)
    if not point_ok(proposal):
        log('no_confirmed_point',response=proposal);return
    request=dict(cmd='review_point',frame_id=fid,rgb_hash=sha256(raw).hexdigest(),
                 overlay_hash=sha256(overlay).hexdigest(),proposal=proposal)
    response,cut=client._request(request)
    if not response.get('found') or not cut:
        log(response.get('reason','missing_preview'));return
    if not validate(ask,goal,reference,raw,cut):
        log('ownership_denied');return
    response,_=client._request(dict(request,commit=response['token']))
    if not response.get('found'):
        log(response.get('reason','commit_failed'));return
    mid=response['mask_id']
    log('supplemented',mask_id=mid,point=proposal['xy'])
    return mid

class PointFallback:
    def _other_reference(self,job,ret):
        # One alternate reference at most. Do not attach it to the active clue.
        if not job.get('groups') or not hasattr(self,'_hint_pool'):return
        for j in sorted(self._hint_pool().values(),key=lambda x:-x['step']):
            if (j.get('intake')!='sol_without_sam' or j.get('status') not in ('waiting','unmapped')
                or not j.get('orig') or not j.get('xy') or not j.get('cue')
                or not 0 < job['step']-j['step'] <= 24 or j['orig'] in (ret['reference'],job['rgb'])
                or j.get('raw_hash')!=sha256(j['orig']).hexdigest()
                or self._linked_instance(j) is not None):continue
            from unselected_relook import observation_key
            if observation_key(j) in getattr(self,'_acquire_used',set()):continue
            return dict(reference=j['orig'],digest=ret['digest'],xy=j['xy'],cue=j['cue'],source_fid=j['frame'])

    def _review_source(self,obs,job):
        if job.get('point_attempted') and job.get('phase')=='pick':return
        ret=job.get('retained_pre_turn')
        super()._review_source(obs,job)
        if (not ret or ret.get('source_match') is not None or ret.get('motion_review',(None,))[0]=='excluded'
            or job.get('phase') not in ('done','pick') or getattr(obs,'goal_type',None)=='image'
            or self._goal_images_payload() or job.get('point_attempted') or job.get('cids')):
            return
        fid=job['fid']
        raw=job.get('rgb')
        if not raw or sha256(raw).hexdigest()!=ret['digest'] or not ret.get('reference'):return
        meta,overlay=self.client.som_segment(fid)
        if meta.get('frame_id')!=fid or not overlay:return
        if getattr(self,'_point_owner',None) is not self._proposal_queue:
            self._point_owner=self._proposal_queue
            self._point_seen=set()
            self._point_coordinates={}
        key=(ret['digest'],job['goal'],sha256(ret['reference']).digest(),tuple(ret['xy']))
        if key in self._point_seen:return
        self._point_seen.add(key)
        job['point_attempted']=True
        def ask(kind,prompt,images):return self._chat(obs,job,kind,prompt,images)
        reasons=[]
        def note(status,**kw):
            if status=='supplemented':
                self._point_coordinates[(fid,kw['mask_id'])]=dict(xy=kw['point'],digest=ret['digest'])
            reasons.append((status,kw.get('response')))
            self._route_log(obs,'point_relook',frame=fid,status=status,**kw)
        mid=supplement(self.client,ask,job['goal'],ret['reference'],raw,overlay,fid,ret['cue'],ret['xy'],note)
        active=ret
        if mid is None and reasons:
            status,answer=reasons[-1]
            if status=='no_confirmed_point' and isinstance(answer,dict) and answer.get('same_object') is False:
                alt=self._other_reference(job,ret)
                if alt:
                    altkey=(alt['digest'],job['goal'],sha256(alt['reference']).digest(),tuple(alt['xy']))
                    if altkey in self._point_seen:return
                    self._point_seen.add(altkey)
                    note('check_independent_clue',source_frame=alt['source_fid'])
                    active=alt
                    mid=supplement(self.client,ask,job['goal'],alt['reference'],raw,overlay,fid,alt['cue'],alt['xy'],note)
        if mid is None:return
        # The original selector is called on the full refreshed menu. It may still decline.
        retry=dict(job,retained_pre_turn=dict(active),groups=[],ids=[],cids=[],phase='select',retries=0)
        # The native same-step cache assumes the mask menu cannot change. Only
        # refresh the presentation when the mapper proves it really changed.
        new_meta,new_image=self.client.som_segment(fid)
        if (not new_image or new_image==overlay or new_meta.get('frame_id')!=fid
            or mid not in {m['mask_id'] for m in new_meta.get('masks',[])}
            or mid in {m['mask_id'] for m in meta.get('masks',[])}):
            note('unverified_menu_revision');return
        proposed=getattr(self,'_som_proposed',{})
        previous=proposed.pop(fid,None)
        try:
            super()._review_source(obs,retry)
        finally:
            if previous is not None:
                if fid in proposed:
                    proposed[fid]['count']+=previous.get('count',0)
                    if previous.get('step')==int(obs.step_count):
                        proposed[fid]['round_count']+=previous.get('round_count',0)
                else:proposed[fid]=previous
        accepted=(retry.get('phase')=='pick' and retry['retained_pre_turn'].get('source_match')==mid
                  and any(mid in ids for _,ids in retry.get('groups',[])))
        note('native_reselected' if accepted else 'native_not_selected',mask_id=mid)
        if accepted:
            if active is ret:ret.update(retry['retained_pre_turn'])
            else:
                job['independent_relook']={'frame':active['source_fid'],'mask_id':mid}
                note('independent_mask_queued',mask_id=mid,source_frame=active['source_fid'])
            # Preserve all unrelated previous nominations and ignore extra additions.
            groups=[(k,list(ids)) for k,ids in job.get('groups',[])]
            for k,ids in retry['groups']:
                if mid not in ids:continue
                existing=next((xs for i,xs in groups if i==k),None)
                if existing is None:groups.append((k,[mid]))
                elif mid not in existing:existing.append(mid)
            job.update(groups=groups,phase='pick',selected_overlay_hash=retry['selected_overlay_hash'],
                       due=int(obs.step_count),retries=0)
