"""Fuse explicit semantic votes only on native, metric-verified, distinct views.
The judge has no simulator annotations, scene identifier, required count or score.
"""
import numpy as np
from attachment_class import task_name

def evidence_vote(first,review,label,stats):
    if not isinstance(review,dict) or not isinstance(first,dict) or not label:
        return 'invalid'
    normalize=lambda x:' '.join(str(x or '').strip().lower().replace('_',' ').split())
    label=normalize(label)
    if review.get('confidence')!='medium' or normalize(review.get('task_label'))!=label:
        return 'not_moderate_match'
    if not all(review.get(k) is True for k in ('same_instance','resolves_support','exact_match','distinct_object_visible')):
        return 'unresolved'
    if not all(normalize(x.get(k)) for x in (first,review) for k in ('physical_type','support')):
        return 'no_support_description'
    specific=normalize(first.get('task_label'))
    if first.get('distinct_object_visible') is not True:return 'no_physical_source'
    if first.get('exact_match') is False:
        # Only a more specific name for an object in the same family can be disputed.
        if (not specific.endswith(' '+label) or first.get('confidence')!='high'):
            return 'class_conflict'
    elif first.get('exact_match') is not True or specific!=label or first.get('confidence')!='medium':
        return 'weak_initial_vote'
    if not all(stats.get(k) is True for k in ('native_mask_accepted','native_binding','source_verified','live_gate')):
        return 'missing_native_evidence'
    for key,minimum in [('current_support',73),('extra_support',45),('camera_gap_m',.2),('source_gap_m',.2)]:
        n=stats.get(key)
        if type(n) not in (int,float) or not np.isfinite(n) or n<minimum:return 'weak_'+key
    return 'joint_confirmation'

class EpisodeVotes:
    def _evidence_rows(self):
        if getattr(self,'_vote_episode',None) is not self._proposal_queue:
            self._vote_episode=self._proposal_queue
            self._vote_rows={}
        return self._vote_rows

    def _route_log(self,obs,event,**fields):
        # Snapshot only calls made by our own visual pathway, before any evaluation.
        if event in ('surface_verdict','bound_native_review') and fields.get('cid'):
            row=self._evidence_rows().setdefault(fields['cid'],{})
            if event=='surface_verdict':
                row['surface']=(fields.get('effective')=='ACCEPT' and not fields.get('source_color_veto')
                     and fields.get('ownership')=='selected' and fields.get('category_evidence')=='diagnostic')
                row['fid']=fields.get('frame_id')
            else:
                row['bound']=(fields.get('verdict')=='ACCEPT' and fields.get('basis')=='diagnostic_pixel_on_native_selection')
                row['source_hash']=fields.get('source_hash')
                row['origin']=fields.get('source_frame')
        return super()._route_log(obs,event,**fields)

    def _ask_observed_report(self,obs,evidence):
        self._vote_input=evidence
        try:return super()._ask_observed_report(obs,evidence)
        finally:self._vote_input=None

    def _judge_disagreement(self,obs,node,cat,res,other,cid,anchor,support,gap):
        proof=getattr(self,'_vote_input',None) or {}
        record=self._evidence_rows().get(cid,{})
        cam=self._metric_instance_camera.frames
        now,ref=cam.get(int(obs.step_count)),cam.get(anchor.source_step)
        gap0=float(np.linalg.norm(now.pose[:3,3]-ref.pose[:3,3])) if now and ref else 0.
        surface=getattr(self,'_surface',{}).get(cid,{})
        fid=surface.get('fid')
        digest=surface.get('raw_hash')
        valid=bool(digest and record.get('source_hash')==digest and fid is not None
             and record.get('fid')==record.get('origin')==fid and self._metric_instance_frame_verified.get(fid)==(anchor.source_step,digest))
        stats=dict(native_mask_accepted=record.get('surface') is True,native_binding=record.get('bound') is True,
             source_verified=valid,live_gate=proof.get('node') is node and proof.get('cid')==cid,
             current_support=int(proof.get('support',0)),extra_support=int(support),
             camera_gap_m=float(gap),source_gap_m=gap0)
        from goal_contract import vote_label
        label=vote_label(obs.goal_text,cat,res,other)
        vote=evidence_vote(res,other,label,stats)
        self._route_log(obs,'joint_class_review',instance=node.iid,candidate=cid,reason=vote,metrics=stats)
        return vote=='joint_confirmation'
