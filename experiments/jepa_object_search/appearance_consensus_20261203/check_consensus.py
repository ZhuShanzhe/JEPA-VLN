"""Offline checks with injected v2 replies and separately controlled surface colors."""
import json
from pathlib import Path
from types import SimpleNamespace as S

import cv2
import numpy as np
from consensus_agent import AppearanceConsensusAgent, AppearanceSurfaceAgent, apply_consensus_verdict, consensus_profile
from surface_agent import apply_surface_verdict, build_surface_review, encode
from surface_mapper import bind_rows,extent
from check_surface import base_answer,synthetic_mask
from check_color_hold import make,tick


def pixels(mask,lab,reference=(76,0,0)):
    data=np.empty((*mask.shape,3),np.float32)
    data[:]=reference;data[mask]=lab
    return np.round(cv2.cvtColor(data,cv2.COLOR_Lab2BGR).clip(0,1)*255).astype(np.uint8)


def compare(rgb,mask,answer):
    raw=encode(rgb)
    _,_,_,m=build_surface_review(raw,extent(mask),'Find the light neutral chairs.','candidate',mask=mask)
    profile=consensus_profile(raw,mask,m)
    result=apply_consensus_verdict(answer,m,profile)
    return result,m,profile


def injected(policy_type,pic,mask,answer):
    goal='Find the light neutral chairs.'
    a=make(goal=goal);a.__class__=policy_type
    fid,mid,cid=51,9,'test_native'
    seg=dict(bbox=extent(mask),mask=mask,mask_id=mid)
    response=dict(candidates=[dict(candidate_id=cid,mask_id=mid,frame_id=fid,bbox=seg['bbox'],pixel_norm=[200,200])])
    bind_rows(S(_som_cache={fid:dict(masks=[seg],shape=mask.shape)},_ground_candidates={cid:dict(frame_id=fid,**seg)}),fid,response)
    src=encode(pic)
    a.client.pick_segment=lambda f,ids:response
    a.client.image=src
    a.client.get_candidate_evidence=lambda c:({'found':True,'frame_id':fid,'candidate_id':c},src)
    a._last_observation.rgb=pic[...,::-1].copy()
    actual=[]
    def model(prompt,images,trace_kind):
        actual.append((trace_kind,prompt,images))
        return {'selected':[{'mask_id':mid}]} if trace_kind=='native_cue_select' else dict(answer)
    a.vlm.chat_json=model;tick(a,0)
    assert len(actual)==2 and a._proposal_queue[cid]['status']=='pending'
    return a,actual,cid


def verify():
    mask=synthetic_mask()
    conflict=base_answer(verdict='REJECT',surface_finish='definitely_different',color_relation='incompatible')
    pic=pixels(mask,(80,2,13))
    result,m,p=compare(pic,mask,conflict)
    assert result['consensus_override'] and result['verdict']=='ACCEPT'
    assert apply_surface_verdict(conflict,m)['verdict']=='REJECT'
    tests=['broad_light_warm_pure_color_conflict']
    for name,lab in [('pale_green',(80,-10,5)),('pale_pink',(81,11,1)),('light_blue',(80,-1,-12)),
                     ('yellow',(85,-4,59)),('dark',(31,1,12))]:
        assert not compare(pixels(mask,lab),mask,conflict)[0]['consensus_override'],name
        tests.append(name)
    variant=pic.copy()
    loc=np.where(mask);n=len(loc[0])//3
    variant[loc[0][:n],loc[1][:n]]=pixels(mask,(80,14,0))[loc[0][:n],loc[1][:n]]
    assert not compare(variant,mask,conflict)[0]['consensus_override']
    tests.append('multi_tint_quartile')
    assert not compare(pixels(mask,(80,2,14),(38,20,28)),mask,conflict)[0]['consensus_override']
    tests.append('no_local_reference_no_override')
    assert not compare(pixels(mask,(80,6,13),(76,-6,0)),mask,conflict)[0]['consensus_override']
    tests.append('raw_warm_corrected_pink_no_override')
    for name,fields in [('wrong_object',{'object_type':'other'}),('adjacent',{'ownership':'adjacent_only'}),
            ('poor_illumination',{'lighting':'ambiguous'}),('specific_shade',{'requested_family':'exact_or_exclusion'}),
            ('other_issue',{'other_attributes':'uncertain'}),('other_family',{'requested_family':'other'}),
            ('insufficient_features',{'category_evidence':'insufficient'}),('no_color_disagreement',{'color_relation':'match'}),
            ('model_did_not_reject',{'verdict':'UNCERTAIN'})]:
        response=dict(conflict,**fields)
        new=apply_consensus_verdict(response,m,p);old=apply_surface_verdict(response,m)
        assert not new['consensus_override'] and new['verdict']==old['verdict'],name
        tests.append(name)
    a1,r1,c1=injected(AppearanceSurfaceAgent,pic,mask,conflict)
    a2,r2,c2=injected(AppearanceConsensusAgent,pic,mask,conflict)
    assert r1==r2 and a1._held[c1]['advice']=='REJECT' and a2._held[c2]['advice']=='ACCEPT'
    events=[v for k,v in a2.events if k=='surface_verdict']
    assert len(events)==1 and events[0]['previous_effective']=='REJECT' and events[0]['effective']=='ACCEPT'
    assert a2._tool_commit_candidates([dict(candidate_id=c2,verdict='REJECT')],a2._last_observation.goal_text)['rejected']==[c2]
    tests+=['same_native_selection_request','same_v2_appearance_prompt_labels_and_pixel_bytes',
            'one_actual_final_advisory_receipt','native_can_still_reject_after_override']
    for name in ('_build_decider_input','_decider_next','_register_picked_candidates','_route_action','_report_found'):
        assert getattr(AppearanceSurfaceAgent,name) is getattr(AppearanceConsensusAgent,name)
    tests.append('native_decider_prompts_registration_report_and_route_identical')
    return dict(passed=len(tests),checks=tests,paid_calls=0,
                scope='Synthetic masks/colors and injected response after actual policy request construction.')


if __name__=='__main__':
    result=verify();Path(__file__).with_name('interface_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
