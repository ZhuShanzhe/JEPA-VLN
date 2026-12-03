"""Free interface regression for task-relative color advice and native authority."""
import json
from pathlib import Path
from unittest.mock import patch

from tolerance_agent import (
    APPEARANCE_POLICY, AppearanceToleranceAgent, NativeColorHoldAgent,
    apply_appearance_verdict, build_appearance_review, previous_review)
from check_color_hold import make,tick


def answer(obj='match',requested=True,color='match',other='none',raw='ACCEPT'):
    return dict(object_type=obj,color_requested=requested,color_relation=color,other_attributes=other,
                verdict=raw,reason='injected visual attributes for interface test')


def run():
    results=[]
    fields=[
        ('color_match',answer(),'ACCEPT'),
        ('compatible_near_shade',answer(color='compatible_shade'),'ACCEPT'),
        ('unconstrained_color',answer(requested=False,color='unconstrained'),'ACCEPT'),
        ('different_object_even_if_right_color',answer(obj='other'),'REJECT'),
        ('wrong_color_even_if_raw_accept',answer(color='incompatible'),'REJECT'),
        ('sibling_shade_cannot_rescue_other_required_attribute',answer(color='compatible_shade',other='contradicted'),'REJECT'),
        ('ambiguous_light',answer(color='uncertain'),'UNCERTAIN'),
        ('uncertain_object',answer(obj='uncertain'),'UNCERTAIN'),
        ('requested_color_claimed_unconstrained',answer(color='unconstrained'),'UNCERTAIN'),
        ('not_requested_but_color_claimed',answer(requested=False),'UNCERTAIN'),
        ('missing_attributes',dict(verdict='ACCEPT'),'UNCERTAIN'),
        ('conflicting_raw_reject_and_field_support',answer(raw='REJECT'),'UNCERTAIN')]
    for label,data,expected in fields:
        assert apply_appearance_verdict(data)['verdict']==expected,label
        results.append(label)
    for goal,advice,expected in (
        ('Find three white doors.',answer(color='compatible_shade'),'ACCEPT'),
        ('Find the blue chairs.',answer(color='uncertain'),'UNCERTAIN'),
        ('Find the blue chairs.',answer(color='incompatible'),'REJECT')):
        a=make(goal=goal);a.__class__=AppearanceToleranceAgent
        obs=a._last_observation;calls=[]
        def reply(prompt,images,trace_kind):
            calls.append((trace_kind,prompt,images))
            return dict(selected=[dict(mask_id=9)]) if trace_kind=='native_cue_select' else advice
        a.vlm.chat_json=reply
        tick(a,0)
        cid='native_9'
        row=a._proposal_queue[cid]
        native_panel=a.client.get_candidate_evidence(cid)[1]
        args=(a.client.image,row['bbox'],goal,cid,None,native_panel)
        prompt,images,rect=build_appearance_review(*args)
        _,old_images,old_rect=previous_review(*args)
        assert len(calls)==2 and APPEARANCE_POLICY not in calls[0][1]
        assert calls[1]==('native_cue_appearance',prompt,images)
        assert images==old_images and rect==old_rect
        assert a._held[cid]['advice']==expected and row['status']=='pending'
        assert [v['effective'] for k,v in a.events if k=='appearance_tolerance_verdict']==[expected]
        # The original upper can accept, irrespective of any first-pass advice.
        out=a._tool_commit_candidates([dict(candidate_id=cid,verdict='ACCEPT',reason='independent native judgment')],goal)
        assert out['accepted_count']==1
        results.append('same_images_real_queue_native_can_accept_after_'+expected.lower())
    a=make();a.__class__=AppearanceToleranceAgent
    with patch.object(NativeColorHoldAgent,'_build_decider_input',return_value=({'native':'same'},b'map')):
        state,raster=a._build_decider_input(None)
        assert state=={'native':'same','appearance_review_policy':APPEARANCE_POLICY} and raster==b'map'
    def custom_handler(agent,obs,event,images=None,state_fn=None):return state_fn()
    with patch.object(NativeColorHoldAgent,'_decider_next',custom_handler):
        state,raster=a._decider_next(None,'arrival',images=[('source',b'RGB')],state_fn=lambda:({'original':True},b'map'))
        assert state=={'original':True,'appearance_review_policy':APPEARANCE_POLICY} and raster==b'map'
    results+=['native_high_level_receives_same_policy','native_event_specific_state_has_policy']
    for name in ('_tool_propose_candidates','_tool_pick_segment','_tool_commit_candidates','_report_found',
                 '_should_finish','_route_source','_route_inputs','_route_action','_explore_follow','_submit_pick'):
        assert getattr(AppearanceToleranceAgent,name) is getattr(NativeColorHoldAgent,name)
    results.append('native_final_decision_and_previous_jepa_motion_unchanged')
    return dict(passed=len(results),checks=results,paid_calls=0,scope='Injected attribute relationships and mocked VLM replies; no perceptual or navigation score.')


if __name__=='__main__':
    result=run()
    Path(__file__).with_name('interface_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
