"""Source-bound ownership review with the official three-field commit tool."""
from pathlib import Path
from collections import ChainMap
from types import SimpleNamespace
import hashlib
import importlib.util
import sys
from copy import copy

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'native_consistent_dispatch_20261203'))
from consistent_dispatch_agent import ConsistentDispatchAgent,PendingDispatchAgent,identity_evidence


SYSTEM=('You inspect one native image region for an embodied visual search system. Return precisely one JSON '
        'classification object matching the user-provided fields. You have no tools or actions on this turn.')


def bound_messages(goal,cid,fid,mid,calibrated,box,shape):
    height,width=shape
    policy=('The earlier task parse identified a broad light-neutral color family. Independently assess the source '
            'color in context and state any actual color conflict. A rare exact-shade or exclusion request overrides broad family.'
            if calibrated else 'Evaluate requested colors in the original source under its room illumination.')
    prompt=(f'Goal: {goal}. Candidate ID "{cid}" is native region {mid} from source frame {fid}. '
            f'The FIRST image is the ORIGINAL full image (width={width}, height={height}). Selected region envelope '
            f'in that image, xyxy pixels: {list(box)}. In the SECOND image, LEFT shows the selected pixels in true '
            'color and hides the surroundings. RIGHT shows excluded pixels and hides the selection. An adjacent '
            'object visible only on the right does not belong to the selection. Determine whether the selected '
            'pixels carry a diagnostic part or characteristic boundary of the requested object. An ordinary flat '
            'patch, rectangular shape or matching color is insufficient alone. Examine whether a proposed part '
            'is attached to the selected surface or merely visible behind it. ' + policy +
            ' Return JSON only, with exactly these fields: candidate_id, object_type (match/other/uncertain), '
            'ownership (selected/adjacent_only/uncertain), evidence_type (diagnostic_part/distinctive_boundary/'
            'distinctive_texture/generic_surface/none), evidence (short explanation), '
            'points_1000 (up to three [x,y] locations of actual diagnostic evidence in the FIRST full image, '
            'both axes normalized from 0 to 1000, or [] if unavailable), '
            'other_attributes (supported/contradicted/uncertain/none), requested_family (broad_light_neutral/'
            'other/exact_or_exclusion/none), lighting (adequate/ambiguous), color (compatible/incompatible/uncertain/'
            'not_requested), verdict (ACCEPT/REJECT/UNCERTAIN). Use UNCERTAIN for an ambiguous or incomplete view. '
            'Use REJECT for a clear category, ownership or required-attribute mismatch.')
    return SYSTEM,prompt


def bound_review(answer,cid,mask,calibrated,color_opinion=None):
    answer=answer if isinstance(answer,dict) else {}
    reason=str(answer.get('evidence') or '')[:260]
    category=answer.get('object_type');owner=answer.get('ownership');attr=answer.get('other_attributes')
    color=answer.get('color');proposed=answer.get('verdict')
    verdict='UNCERTAIN';why='review_incomplete_or_ambiguous'
    points=answer.get('points_1000');belongs=False
    if isinstance(mask,np.ndarray) and mask.dtype==bool and mask.ndim==2 and isinstance(points,list):
        h,w=mask.shape
        for v in points[:3]:
            if (isinstance(v,list) and len(v)==2 and all(type(x) in (int,float) and np.isfinite(x)
                                                         and 0<=x<=1000 for x in v)):
                x=min(w-1,int(v[0]*w/1000));y=min(h-1,int(v[1]*h/1000))
                belongs=belongs or bool(mask[y,x])
    diagnostic=(category=='match' and owner=='selected' and attr in ('supported','none') and belongs and
                answer.get('evidence_type') in ('diagnostic_part','distinctive_boundary','distinctive_texture'))
    eligible=(diagnostic and calibrated and answer.get('requested_family')=='broad_light_neutral' and
              answer.get('lighting')=='adequate' and color=='incompatible')
    if answer.get('candidate_id')!=cid or not reason:
        why='missing_bound_id_or_reason'
    elif proposed=='REJECT' and eligible:
        why='color_head_requested'
        if color_opinion is not None:
            shade=color_opinion.get('decision','abstain')
            verdict={'accept':'ACCEPT','reject':'REJECT'}.get(shade,'UNCERTAIN')
            why='color_head_'+str(shade)
    elif proposed=='REJECT' and (category=='other' or owner=='adjacent_only' or attr=='contradicted'
                                  or (color=='incompatible' and (not calibrated or answer.get('requested_family') in ('exact_or_exclusion','other')))):
        verdict='REJECT';why='independent_noncolor_conflict' if calibrated else 'independent_attribute_or_ownership_conflict'
    elif (proposed=='ACCEPT' and category=='match' and owner=='selected' and
          attr in ('supported','none') and color in ('compatible','not_requested')
          and answer.get('evidence_type') in ('diagnostic_part','distinctive_boundary','distinctive_texture')):
        if belongs:verdict='ACCEPT';why='diagnostic_pixel_on_native_selection'
        else:why='diagnostic_pixels_not_on_native_selection'
    elif proposed=='REJECT' and calibrated and color=='incompatible':why='isolated_color_disagreement'
    return dict(candidate_id=cid,verdict=verdict,reason=why+('. '+reason if reason else '')),why


class BoundReviewAgent(ConsistentDispatchAgent):
    def _init_cues(self):
        super()._init_cues()
        if getattr(self,'_bound_session',None) is not self._proposal_queue:
            self._bound_session=self._proposal_queue
            self._bound_answers={}
            self._bound_writing=None
            self._bound_result=None
            self._completed_bound_ids=set()
            self._task_families={}

    def _compare(self,oid,iid):
        saved=getattr(self,'_legacy_identity_surfaces',{})
        if not saved:return super()._compare(oid,iid)
        # Archived surfaces participate only in identities. They cannot start a review,
        # change the color measurement, create a current native proposal or select a route.
        def source_observation(key):
            old=self.instance_store.get_observation(key)
            ref=saved.get(old.candidate_id) if old is not None else None
            if ref and ref['oid']==old.oid and ref['fid']!=old.frame_id:
                old=copy(old)
                old.frame_id=ref['fid']
            return old
        store=SimpleNamespace(get=self.instance_store.get,get_observation=source_observation)
        context=SimpleNamespace(_surface=ChainMap(self._surface,saved),instance_store=store,
            _last_observation=self._last_observation,client=self.client,
            _surface_identity_snapshot=getattr(self,'_surface_identity_snapshot',{}))
        result=identity_evidence(context,oid,iid)
        self._surface_identity_snapshot=context._surface_identity_snapshot
        return result

    def _note(self,obs,event,job,**fields):
        if event=='surface_verdict' and 'raw' in fields:
            self._bound_initial_raw=fields['raw']
        return super()._note(obs,event,job,**fields)

    def _shade(self,obs,job,cid,stage):
        src=self._surface.get(cid,{})
        data=job.get('rgb')
        if not data or src.get('fid')!=job['fid'] or src.get('raw_hash')!=hashlib.sha256(data).hexdigest():
            result={'decision':'abstain','reason':'source_binding_unavailable'}
        else:
            result=self._color_model(data,src['mask'],src['measurement'],requested_family='broad_light_neutral')
        self._route_log(obs,'bound_color_adjudication',cid=cid,source_frame=job['fid'],stage=stage,result=result)
        return result

    @staticmethod
    def _color_model(raw,mask,measurement,requested_family):
        name='native_bound_learned_shade'
        if name not in sys.modules:
            spec=importlib.util.spec_from_file_location(name,HERE/'learned_color_head.py')
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules[name]=module
        return sys.modules[name].adjudicate_color(raw,mask,measurement,requested_family=requested_family)

    def _request(self,obs,job,prompt,images):
        # The semantic request uses an independent classification protocol. Only the returned
        # native tool row is reduced to the three fields declared by the navigation agent.
        if job['phase']=='semantic':return PendingDispatchAgent._request(self,obs,job,prompt,images)
        return super()._request(obs,job,prompt,images)

    def _chat(self,obs,job,kind,prompt,images):
        if kind=='native_cue_appearance':
            self._bound_initial_raw=None
            out=super()._chat(obs,job,kind,prompt,images)
            if not isinstance(out,dict) or not job.get('cids'):return out
            cid=job['cids'][0]
            self._task_families[cid]=out.get('requested_family')
            if (self._bound_initial_raw=='REJECT' and out.get('object_type')=='match' and
                out.get('ownership')=='selected' and out.get('category_evidence')=='diagnostic' and
                str(out.get('visual_cue') or '').strip() and out.get('lighting')=='adequate' and
                out.get('other_attributes') in ('none','supported') and out.get('requested_family')=='broad_light_neutral' and
                out.get('color_requested') is True and out.get('color_relation')=='incompatible'):
                shade=self._shade(obs,job,cid,'appearance')
                effective={'accept':'ACCEPT','reject':'REJECT'}.get(shade.get('decision'),'UNCERTAIN')
                self._route_log(obs,'bound_appearance_disposition',cid=cid,source_frame=job['fid'],
                    raw=self._bound_initial_raw,old_effective=out.get('verdict'),new_effective=effective)
                if effective!='ACCEPT':self._color_binding.pop(cid,None)
                return dict(out,verdict=effective,reason='Bound learned color review: '+str(shade.get('decision','abstain')))
            return out
        if kind!='native_pending_review':return super()._chat(obs,job,kind,prompt,images)
        cid=job['cid'];binding=self._surface[cid]
        tag=(job['episode'],job['goal'],job['fid'],job['mask_id'],job['digest'],job['ix'])
        if tag in self._bound_answers:
            cached=self._bound_answers[tag]
            row=dict(cached,candidate_id=cid);origin='same_source_cached';why='previously_classified'
        else:
            calibrated=self._task_families.get(cid)=='broad_light_neutral'
            system,prompt=bound_messages(job['goal'],cid,job['fid'],job['mask_id'],calibrated,
                                         self._proposal_queue[cid]['bbox'],binding['mask'].shape)
            self.vlm.set_trace_context(episode=job['episode'],step=int(obs.step_count),goal_text=job['goal'],
                event=kind,source_frame=job['fid'],source_step=job['step'],candidate_id=cid)
            try:answer=self.vlm.chat_json(prompt,images=images,trace_kind=kind,system_prompt=system)
            finally:self.vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),goal_text=obs.goal_text)
            if answer is None and getattr(self.vlm,'_last_error',None):return None
            row,why=bound_review(answer,cid,binding['mask'],calibrated)
            if why=='color_head_requested':
                shade=self._shade(obs,job,cid,'independent')
                row,why=bound_review(answer,cid,binding['mask'],calibrated,shade)
            self._bound_answers[tag]=row.copy();origin='independent_classifier'
        self._completed_bound_ids.add(cid)
        self._route_log(obs,'bound_native_review',cid=cid,source_frame=job['fid'],origin=origin,
                        verdict=row['verdict'],basis=why,source_hash=job['digest'])
        return dict(tool_call=dict(name='commit_candidates',reviews=[row]))

    def _semantic(self,obs,job):
        self._bound_writing=job['cid']
        try:return PendingDispatchAgent._semantic(self,obs,job)
        finally:self._bound_writing=None

    def _tool_commit_candidates(self,reviews,label=''):
        self._init_cues()
        base=super(ConsistentDispatchAgent,self)._tool_commit_candidates
        if self._bound_writing is not None:
            answer=base(reviews,label)
            self._bound_result=answer
            return answer
        if not isinstance(reviews,(list,tuple)):return base(reviews,label)
        normal=[];processed=[];unchanged=[]
        for r in reviews:
            cid=r.get('candidate_id') if isinstance(r,dict) else None
            job=self._dispatch_jobs.get(('semantic',cid))
            if cid in self._completed_bound_ids and self._proposal_queue.get(cid,{}).get('status')!='pending':
                unchanged.append(dict(candidate_id=cid,status=self._proposal_queue[cid].get('status')))
                continue
            if not job or not self._valid(self._last_observation,job):
                normal.append(r);continue
            self._bound_result=None
            job['attempts']+=1
            self._semantic(self._last_observation,job)
            if self._bound_result is not None:processed.append(self._bound_result)
        if not processed and not unchanged:return base(normal,label) if normal else dict(instances=[],accepted_count=0)
        if normal:processed.append(base(normal,label))
        # Preserve native returned images/geometry/duplicate tickets also in mixed batches.
        out=dict(instances=[],accepted_count=0)
        for part in processed:
            for k,v in part.items():
                if k=='accepted_count':out[k]+=v
                elif isinstance(v,list):out.setdefault(k,[]).extend(v)
                else:out[k]=v
        if unchanged:out['already_reviewed']=unchanged
        out['next']=('These candidate verdicts were consumed by the native tool. Earlier uncertainty needs '
                     'new visual evidence; choose a movement or an outstanding identity decision next.')
        return out

    def _build_decider_input(self,observation,local_map=False):
        state,raster=super()._build_decider_input(observation,local_map)
        state=dict(state)
        state.pop('bound_semantic_review',None)
        advice=state.get('candidate_appearance_advice')
        if isinstance(advice,dict):
            rows=[v for v in advice.get('candidates',[]) if v['candidate_id'] not in self._completed_bound_ids]
            state.pop('candidate_appearance_advice',None)
            if rows:state['candidate_appearance_advice']=dict(candidates=rows,meaning='Pending independent reviews.')
        self._pending_decision_images[:]=[(k,v) for k,v in self._pending_decision_images
                                          if not(k.startswith('original_color_') and k[len('original_color_'):] in self._completed_bound_ids)]
        return state,raster
