import json
from pathlib import Path
from types import SimpleNamespace as S
from unittest.mock import patch

from bound_review_agent import BoundReviewAgent,SYSTEM,bound_review
from check_consensus import injected,pixels,base_answer,synthetic_mask
from check_dispatch import tick


def create(initial=None,shade='accept'):
    mask=synthetic_mask()
    calls=[]
    def model(raw,mask,measure,requested_family):
        calls.append((raw,requested_family));return {'decision':shade}
    with patch.object(BoundReviewAgent,'_color_model',staticmethod(model)):
        a,_,cid=injected(BoundReviewAgent,pixels(mask,(80,2,13)),mask,initial or base_answer())
    a._dup_ledger={}
    a.mode='nav';a.target_instance_id=91;a._adjusting=True
    a.decision_loop=S(max_tool_rounds=15,tools={'commit_candidates':a._tool_commit_candidates,
                                             'resolve_duplicate':a._tool_resolve_duplicate})
    a._color_model=model
    a._model_calls=[];a._shade_calls=calls
    y,x=mask.nonzero()
    a.good=[(float(x[len(x)//2])+.25)*1000/mask.shape[1],(float(y[len(x)//2])+.25)*1000/mask.shape[0]]
    return a,cid


def classifier(a,cid,**updates):
    answer=dict(candidate_id=cid,verdict='ACCEPT',object_type='match',ownership='selected',other_attributes='none',
                requested_family='broad_light_neutral',lighting='adequate',color='compatible',evidence_type='diagnostic_part',
                points_1000=[a.good],evidence='Identifiable attached part on the chosen surface.')
    answer.update(updates)
    def call(prompt,images,trace_kind,system_prompt):
        assert system_prompt==SYSTEM and 'tool_call' not in prompt and trace_kind=='native_pending_review'
        assert images[0][0]=='source_frame' and images[1][0]=='selected_'+cid
        a._model_calls.append('review')
        return answer
    a.vlm.chat_json=call
    return answer


def verify():
    checks=[]
    for label,extra,expected in [
        ('native_target',{},'accept'),('native_wall',dict(verdict='REJECT',object_type='other'),'reject'),
        ('native_color_only',dict(verdict='REJECT',color='incompatible'),'accept'),
        ('unclear_feature',dict(evidence_type='generic_surface'),'uncertain'),
        ('pixel_outside_mask',dict(points_1000=[[0,0]]),'uncertain'),
        ('exact_exclusion',dict(verdict='REJECT',color='incompatible',requested_family='exact_or_exclusion'),'reject'),
        ('rejected_adjacent_region',dict(verdict='REJECT',ownership='adjacent_only',color='incompatible'),'reject')]:
        a,cid=create();classifier(a,cid,**extra)
        # Original, unmodified three-field tool row arrives while a calibrated review is pending.
        standard=dict(candidate_id=cid,verdict='ACCEPT',reason='regular original planner response')
        direct=a._tool_commit_candidates([standard])
        assert direct.get('accepted_count',0)==int(expected=='accept')
        assert a._proposal_queue[cid]['status'] in (expected,'active' if expected=='accept' else expected)
        for _ in range(15):
            assert a._tool_commit_candidates([standard]).get('already_reviewed')
        tick(a,1)
        assert a._model_calls==['review'] and len(a._shade_calls)==int(label=='native_color_only')
        checks.append(label+'_original_tool_idempotent')
    a,cid=create()
    a.vlm.chat_json=lambda *args,**kwargs:{'tool_call':{'name':'commit_candidates','reviews':[dict(candidate_id=cid,verdict='ACCEPT',reason='old model answer')]}}
    tick(a,1)
    assert a._proposal_queue[cid]['status']=='uncertain' and not a._dispatch_jobs
    checks.append('unexpected_old_schema_consumes_uncertain_once')
    color=base_answer(verdict='REJECT',surface_finish='definitely_different',color_relation='incompatible')
    for outcome,expected in [('accept','ACCEPT'),('reject','REJECT'),('abstain','UNCERTAIN')]:
        a,cid=create(color,outcome)
        assert len(a._shade_calls)==1 and a._held[cid]['advice']==expected
        assert (('semantic',cid) in a._dispatch_jobs)==(expected=='ACCEPT')
        out=[v for e,v in a.events if e=='bound_appearance_disposition'][-1]
        assert out['raw']=='REJECT' and out['old_effective']=='ACCEPT' and out['new_effective']==expected
        checks.append('original_color_conflict_rechecked_before_enqueue_'+outcome)
    for why,extra in [('class',dict(object_type='other')),('wrong_owner',dict(ownership='adjacent_only')),
                      ('exact',dict(requested_family='exact_or_exclusion')),('other_attribute',dict(other_attributes='contradicted'))]:
        a,cid=create(dict(color,**extra))
        assert len(a._shade_calls)==0
        checks.append('color_head_never_overrides_'+why)
    return dict(passed=len(checks),checks=checks,api_calls=0,real_navigation_episodes=0)


if __name__=='__main__':
    report=verify();Path(__file__).with_name('interface_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
