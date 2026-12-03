"""Keep calibrated surface evidence and candidate identity bound to their actual source."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'native_pending_dispatch_20261203'))
from pending_dispatch_agent import PendingDispatchAgent
from consensus_agent import consensus_profile
# The upstream environment already imports a separate module with this filename.
_geometry_spec=importlib.util.spec_from_file_location('consistent_native_surface_identity',HERE/'identity_evidence.py')
_geometry=importlib.util.module_from_spec(_geometry_spec)
_geometry_spec.loader.exec_module(_geometry)
identity_evidence=_geometry.identity_evidence


SEMANTIC_CONTRACT=(
    "The bound appearance assessment and calibrated original pixels support the requested broad light-neutral "
    "color family on THIS selected region. Off-white or faintly warm hue by itself is consistent with that "
    "family. Decide independently whether this SINGLE SAM selection actually belongs to the requested object. "
    "The LEFT pane shows selected pixels and the RIGHT pane shows excluded context. A distinctive part or object "
    "only visible on the RIGHT is not evidence that the selected region is the object. Examine the selected "
    "surface boundary and object-specific parts, pose and material. An adjacent surface can match the color "
    "without being part of the object. Partial but diagnostic object views can count. Return the official tool "
    "with verdict/reason and these additional fields WITHIN the review: object_type match/other/uncertain, "
    "ownership selected/adjacent_only/uncertain, category_evidence diagnostic/insufficient, "
    "visual_cue (specific identifying boundary or part owned by the selected object), "
    "other_attributes supported/none/contradicted/uncertain, disagreement none/category/ownership/"
    "other_attribute/color_only/insufficient. ACCEPT needs positive object and ownership evidence. "
    "REJECT needs an actual category, ownership or non-color attribute conflict. If lighting, ownership, or "
    "category cannot be distinguished, use UNCERTAIN; a color name alone cannot settle the proposal.")


def coherent(review):
    v=review.get('verdict');category=review.get('object_type');owner=review.get('ownership')
    evidence=review.get('category_evidence');attributes=review.get('other_attributes');why=review.get('disagreement')
    feature=review.get('visual_cue')
    if v=='UNCERTAIN':
        return True
    if v=='ACCEPT':
        return (category=='match' and owner=='selected' and evidence=='diagnostic' and
                attributes in ('supported','none') and why=='none' and isinstance(feature,str) and bool(feature.strip()))
    if v=='REJECT':
        return ((category=='other' and why=='category') or (owner=='adjacent_only' and why=='ownership')
                or (attributes=='contradicted' and why=='other_attribute'))
    return False


class ConsistentDispatchAgent(PendingDispatchAgent):
    def _init_cues(self):
        super()._init_cues()
        if getattr(self,'_consistent_session',None) is not self._proposal_queue:
            self._consistent_session=self._proposal_queue
            self._color_binding={}
            self._one_native_review=None
            self._identity_rechecks={}
            self._revisit_attempted=set()

    def _chat(self,obs,job,kind,prompt,images):
        out=super()._chat(obs,job,kind,prompt,images)
        if kind!='native_cue_appearance' or not isinstance(out,dict) or not job.get('cids'):return out
        cid=job['cids'][0]
        src=self._surface.get(cid,{})
        if src.get('fid')!=job['fid'] or src.get('raw_hash')!=hashlib.sha256(job['rgb']).hexdigest():return out
        measure=src.get('measurement',{})
        profile=consensus_profile(job['rgb'],src.get('mask'),measure)
        if (profile.get('supports_light_neutral') and out.get('verdict')=='ACCEPT' and
            out.get('object_type')=='match' and out.get('category_evidence')=='diagnostic' and
            out.get('ownership')=='selected' and out.get('color_requested') is True and
            out.get('requested_family')=='broad_light_neutral' and out.get('lighting')=='adequate' and
            out.get('other_attributes') in ('none','supported')):
            self._color_binding[cid]=dict(frame=src['fid'],mid=src['mid'],digest=src['raw_hash'],
                episode=str(obs.episode_id),goal=job['goal'],profile=profile)
        return out

    def _color_bound(self,cid):
        src=self._surface.get(cid,{})
        row=self._proposal_queue.get(cid,{})
        cert=self._color_binding.get(cid,{})
        obs=self._last_observation
        return bool(cert and obs is not None and cert['episode']==str(obs.episode_id) and cert['goal']==obs.goal_text
                    and cert['frame']==row.get('frame_id')==src.get('fid') and cert['mid']==src.get('mid')
                    and cert['digest']==src.get('raw_hash'))

    def _request(self,obs,job,prompt,images):
        scoped=(job['phase']=='semantic' and self._color_bound(job['cid']))
        if scoped:
            prompt+=' '+SEMANTIC_CONTRACT+' Bound pixel evidence: '+json.dumps(self._color_binding[job['cid']]['profile'],sort_keys=True)
        if job['phase']=='identity':
            neighbors=self._dup_ledger.get(job['oid'],{}).get('neighbors',[])
            tests={n['instance_id']:self._compare(job['oid'],n['instance_id']) for n in neighbors}
            prompt+=(' Measured native source-to-source comparisons for each neighbor: '+json.dumps(tests,default=str)+
                 '. Similar category, appearance of the room or close centers alone do not establish identity. '
                 'When attribution is ambiguous, defer. Distinct can only create a new node when distinguished from every neighbor.')
        tool=super()._request(obs,job,prompt,images)
        if not scoped or not isinstance(tool,dict) or tool.get('name')!='commit_candidates':return tool
        rows=tool.get('reviews')
        if not isinstance(rows,list) or len(rows)!=1 or not isinstance(rows[0],dict) or rows[0].get('candidate_id')!=job['cid']:return tool
        row=rows[0]
        if not coherent(row):
            self._retry(obs,job,'bound_color_or_ownership_requires_native_reassessment')
            self._route_log(obs,'consistent_semantic_hold',cid=job['cid'],source_frame=job['fid'],
                            proposed=row.get('verdict'),disagreement=row.get('disagreement'))
            return None
        self._one_native_review=(job['cid'],row.get('verdict'))
        return tool

    def _semantic(self,obs,job):
        try:return super()._semantic(obs,job)
        finally:self._one_native_review=None

    def _tool_commit_candidates(self,reviews,label=''):
        self._init_cues()
        if not isinstance(reviews,list):return super()._tool_commit_candidates(reviews,label)
        send=[];held=[]
        for r in reviews:
            cid=r.get('candidate_id') if isinstance(r,dict) else None
            if (cid and self._color_bound(cid) and self._proposal_queue[cid].get('status')=='pending' and
                self._one_native_review!=(cid,r.get('verdict')) and not coherent(r)):
                held.append(cid)
            else:send.append(r)
        if not held:return super()._tool_commit_candidates(reviews,label)
        answer=super()._tool_commit_candidates(send,label) if send else dict(instances=[],accepted_count=0)
        self._route_log(self._last_observation,'consistent_natural_commit_hold',candidates=held)
        return dict(answer,awaiting_bound_semantic_review=held,next='Keep these pending. '+SEMANTIC_CONTRACT)

    def _compare(self,oid,iid):
        return identity_evidence(self,oid,iid)

    def _owned(self,oid):
        obs=self.instance_store.get_observation(oid)
        return obs is not None and obs.candidate_id in self._surface

    def _hold_identity(self,oid,reason,relations):
        rec=self.instance_store.get_observation(oid)
        if rec is not None and rec.frame_id is not None:
            self._identity_rechecks[oid]=dict(frame=rec.frame_id,cid=rec.candidate_id,reason=reason)
        self._route_log(self._last_observation,'consistent_identity_hold',oid=oid,reason=reason,comparisons=relations)
        return dict(error='Identity remains pending: '+reason,observation_id=oid,next='Reobserve from a separate angle with attributable object and background evidence.')

    def _done(self,obs,job,reason,**extra):
        if (job['phase']=='identity' and reason in ('native_deferred','returned_to_native_queue')
                and job['oid'] in self._dup_ledger and self._owned(job['oid']) and job['oid'] not in self._identity_rechecks):
            self._hold_identity(job['oid'],reason,{})
        return super()._done(obs,job,reason,**extra)

    def _tool_resolve_duplicate(self,observation_id,decision,duplicate_of=None,text=''):
        self._init_cues()
        ledger=self._dup_ledger.get(observation_id,{})
        if ledger and self._owned(observation_id):
            choice=str(decision).upper()
            ids=[n['instance_id'] for n in ledger['neighbors']]
            if choice=='DUPLICATE' and duplicate_of not in ids:
                return self._hold_identity(observation_id,'unreviewed_neighbor',{})
            evidence={i:self._compare(observation_id,i) for i in ids}
            if choice=='DUPLICATE' and (evidence[duplicate_of]['relation']!='same' or
                                        any(s['relation']=='same' for i,s in evidence.items() if i!=duplicate_of)):
                return self._hold_identity(observation_id,'no_unique_correspondence',evidence)
            if choice=='NEW' and (not ids or any(s['relation']!='distinct' for s in evidence.values())):
                return self._hold_identity(observation_id,'not_distinguished_from_each_neighbor',evidence)
            self._route_log(self._last_observation,'consistent_identity_authorized',oid=observation_id,choice=choice,comparisons=evidence)
        out=super()._tool_resolve_duplicate(observation_id,decision,duplicate_of,text)
        if not out.get('error'):self._identity_rechecks.pop(observation_id,None)
        return out

    def _tool_merge_instances(self,instance_id,other_instance_id,text=''):
        # The ordinary planner can merge canonical nodes after duplicate settlement.
        # Once source ownership is known the same comparisons apply at this entry.
        self._init_cues()
        a=self.instance_store.get(instance_id);b=self.instance_store.get(other_instance_id)
        if a and b and a.iid!=b.iid:
            tests=[self._compare(oid,other.iid) for node,other in ((a,b),(b,a)) for oid in node.observation_ids if self._owned(oid)]
            if tests and any(t['relation']!='same' for t in tests):
                self._route_log(self._last_observation,'consistent_merge_hold',first=a.iid,second=b.iid,comparisons=tests)
                return dict(error='Canonical source observations lack consistent same-instance correspondence.')
        return super()._tool_merge_instances(instance_id,other_instance_id,text)

    def _process_queued_picks(self):
        super()._process_queued_picks()
        obs=self._last_observation
        if (not self._identity_rechecks or obs is None or self.mode!='explore' or self.target_instance_id is not None
            or getattr(self,'target_point',None) is not None or self._adjusting or self._scanning
            or self._explore_recovery_stage or getattr(self,'_last_motion_failed',False)):return
        for oid,record in list(self._identity_rechecks.items()):
            if oid not in self._dup_ledger:
                self._identity_rechecks.pop(oid,None);continue
            frame=record['frame']
            if frame not in self._revisit_attempted:
                self._revisit_attempted.add(frame)
                out=self._schedule_revisit(frame)
                self._route_log(obs,'consistent_identity_revisit',oid=oid,frame=frame,navigating=bool(out and out.get('navigating')))
                break

    def _build_decider_input(self,observation,local_map=False):
        state,raster=super()._build_decider_input(observation,local_map)
        ids=[cid for cid in self._color_binding if self._color_bound(cid) and self._proposal_queue[cid].get('status')=='pending']
        if ids:state=dict(state,calibrated_color_candidates=ids,bound_semantic_review=SEMANTIC_CONTRACT)
        if self._identity_rechecks:state=dict(state,unresolved_source_identity=list(self._identity_rechecks.values()))
        return state,raster
