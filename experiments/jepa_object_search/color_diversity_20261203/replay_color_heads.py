"""Run both frozen production heads on identical archived requests, without invoking a VLM."""
from hashlib import sha256
import ast
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import numpy as np
from diverse_bound_agent import BoundReviewAgent,DiverseBoundReviewAgent,HERE,FIRST
import check_trained_binding as trial
from check_color_hold import make
sys.path.insert(0,str(HERE.parent/'appearance_consensus_20261203'))
import fixed_answers as fixtures
from surface_mapper import extent


def fixed(scope,action,mid,mask,images,prompt,measure,log,registered_prompt,image_hashes,previous):
    assert sha256(prompt.encode()).hexdigest()==registered_prompt and log['prompt']==prompt
    assert image_hashes==[sha256(im).hexdigest() for _,im in images]
    assert log['ok'] and log['model']=='gpt-4o-2024-11-20' and len(images)==3
    for (_,raw),spec in zip(images,log['images']):
        assert Path(spec['saved_path']).read_bytes()==raw
    ctx=log['context'];cid=re.search(r'proposed instance \(([^,]+), goal image index None\)',prompt).group(1)
    fid=ctx['source_frame'];answer=log['parsed_output'];rgb=images[0][1]
    records=[]
    for clazz in (BoundReviewAgent,DiverseBoundReviewAgent):
        policy=make(goal=ctx['goal_text']);policy.__class__=clazz;policy._init_cues()
        obs=policy._last_observation;obs.episode_id=ctx['episode'];obs.step_count=ctx['step']
        policy._surface[cid]=dict(raw_hash=sha256(rgb).hexdigest(),fid=fid,mask=mask,mid=mid,pair=images[2][1],measurement=measure)
        saved_box=ast.literal_eval(re.search(r'segment bounding box (\[[^\]]+\])',prompt).group(1))
        assert np.array_equal(saved_box,extent(mask))
        policy._proposal_queue[cid]=dict(candidate_id=cid,status='pending',frame_id=fid,bbox=saved_box)
        def replay(text,images,trace_kind):
            assert text==prompt,(scope,action,mid,next(((text[max(0,i-18):i+72],prompt[max(0,i-18):i+72])
                           for i in range(min(len(text),len(prompt))) if text[i]!=prompt[i]),'length'))
            assert [sha256(b).hexdigest() for _,b in images]==image_hashes
            assert trace_kind==log['kind']
            return answer
        policy.vlm.chat_json=replay
        result=policy._chat(obs,dict(cids=[cid],fid=fid,goal=ctx['goal_text'],step=action-1,rgb=rgb),
                            'native_cue_appearance','',[])
        interventions=[r['result'] for event,r in policy.events if event=='bound_color_adjudication']
        assert len(interventions)<=1
        records.append(dict(effective=result['verdict'],invoked=bool(interventions),
            actual=interventions[0] if interventions else None))
    row=dict(case=scope,source_action=action,mask_id=mid,prompt_sha=registered_prompt,raw_gpt=answer['verdict'],
             color_relation=answer.get('color_relation'),original_surface_rules=previous,first=records[0],second=records[1])
    if (action,mid) in ((241,2),(247,2)) and scope=='task_target_door':
        row['forced_color_only_diagnostic']=[c._color_model(rgb,mask,measure,'broad_light_neutral')
                                             for c in (BoundReviewAgent,DiverseBoundReviewAgent)]
    return row


def run():
    changes=[k for k in DiverseBoundReviewAgent.__dict__ if not k.startswith('__')]
    assert changes==['_color_model']
    real=[]
    for agent in (BoundReviewAgent,DiverseBoundReviewAgent):
        with patch.object(trial,'BoundReviewAgent',agent):
            real.append(trial.verify()['cases'])
    assert len(real[0])==len(real[1])==18
    prior=fixtures.old.read(FIRST/'trained_binding.json')['cases']
    assert real[0]==prior
    closed=[]
    for old,new in zip(*real):
        assert all(old[k]==new[k] for k in ('source_action','region','original','old'))
        closed.append(dict(source_action=old['source_action'],mask_id=old['region'],raw_gpt=old['original'],
           old_hand_rule=old['old'],first=old['new'],second=new['new'],first_head=old['color_head'],second_head=new['color_head']))
    cases=[fixed(*r) for r in fixtures.source_rows()]
    assert len(cases)==12
    # The ownership classifier uses a separate no-tool system, with its own category and color outputs.
    import fixed_ownership as ownership
    from bound_review_agent import bound_review
    samples=ownership.prepare()
    calls=fixtures.old.lines(FIRST/'fixed_ownership_private/calls.jsonl')
    assert len(samples)==len(calls)==2
    own=[]
    for sam,entry in zip(samples,calls):
        assert sam['prompt']==entry['prompt'] and entry['ok'] and entry['model']=='gpt-4o-2024-11-20'
        assert [sha256(v).hexdigest() for _,v in sam['images']]==[sha256(Path(i['saved_path']).read_bytes()).hexdigest() for i in entry['images']]
        sig=sam['sig'];raw=entry['parsed_output'];cid=sig['candidate'];mask=sam['mask'];pair=[]
        for clazz in (BoundReviewAgent,DiverseBoundReviewAgent):
            native,why=bound_review(raw,cid,mask,sam['calibrated'])
            poll=None
            if why=='color_head_requested':
                poll=clazz._color_model(sam['images'][0][1],mask,sam['measurement'],'broad_light_neutral')
                native,why=bound_review(raw,cid,mask,sam['calibrated'],poll)
            pair.append(dict(verdict=native['verdict'],why=why,head=poll))
        own.append(dict(source_action=sig['source_action'],mask_id=sig['region'],gpt_object=raw['object_type'],
            gpt_color=raw['color'],first=pair[0],second=pair[1]))
    legacy_dir=HERE.parent/'appearance_tolerance_20261203'
    legacy=fixtures.old.read(legacy_dir/'registered_rechecks_public.json')
    old_target=[r for r in legacy['rows'] if r['case']=='task_target_door' and r['source_action'] in (241,247)]
    return dict(weight_sha256=[sha256((p/'color_head.json').read_bytes()).hexdigest() for p in (FIRST,HERE)],
        unchanged_method_attributes=True,paid_calls=0,real_navigation_episodes=0,closed_loop_recordings=closed,
        fixed_requests=cases,fixed_ownership=own,older_schema_target_rows=old_target,
        older_schema_limit='Earlier requests had no selected-pixel ownership and lighting fields; they cannot activate the current production color handoff.',
        first_model_reproduced_prior_18=True)


if __name__=='__main__':
    report=run()
    (HERE/'paired_color_replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(closed=len(report['closed_loop_recordings']),fixed=len(report['fixed_requests']),
        independent=len(report['fixed_ownership']),closed_interventions=[r for r in report['closed_loop_recordings'] if r['second_head']],
        fixed_targets=[r for r in report['fixed_requests'] if 'forced_color_only_diagnostic' in r],paid_calls=0)))
