"""Replay actual frozen appearance-model outputs through the production learned-color trigger."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'native_cue_queue_20261203'))
import cue_attribution as audit
from bound_review_agent import BoundReviewAgent
from check_color_hold import make
from surface_agent import build_surface_review


def verify():
    trial,=(ROOT/'native_pending_dispatch_20261203/trials').glob('*/*/accepted.json')
    _,events,proof,calls,reviews,_,_=audit.indices(trial.parent,audit.read(trial))
    numbered=audit.read(trial.with_name('cue_actual_masks_private.json'))
    out=[]
    with np.load(trial.with_name('cue_actual_masks_private.npz')) as masks:
        for e in events:
            if e['event']!='surface_verdict':continue
            cid=e['cid'];fid=e['frame_id'];mid=e['mask_id']
            if not numbered.get(str(fid),{}).get('exact_overlay') or f'{fid}_{mid}' not in masks:continue
            row,=[p for p in proof['proposals'] if p['candidate_id']==cid and p['frame_id']==fid]
            q,=[c for c in calls if c['kind']=='native_cue_appearance' and c.get('ok') and
                 c['context']['source_frame']==fid and c['context']['step']==e['step'] and
                 {i['label']:audit.sha(audit.image_bytes(i)) for i in c['images']}==e['evidence_hashes']]
            raw=audit.image_bytes(q['images'][0]);goal=q['context']['goal_text']
            a=make(goal=goal);a.__class__=BoundReviewAgent;a._init_cues()
            obs=a._last_observation;obs.episode_id=q['context']['episode'];obs.step_count=e['step']
            a._proposal_queue[cid]=dict(row,status='pending')
            m=masks[f'{fid}_{mid}'].astype(bool)
            _,imgs,_,measure=build_surface_review(raw,row['bbox'],goal,cid,mask=m)
            assert measure==e['measurement']
            a._surface[cid]=dict(raw_hash=sha256(raw).hexdigest(),fid=fid,mask=m,mid=mid,
                                 pair=imgs[-1][1],measurement=measure)
            def replay(prompt,images,trace_kind):
                assert prompt==q['prompt'] and trace_kind==q['kind']
                assert images==[(r['label'],audit.image_bytes(r)) for r in q['images']]
                return q['parsed_output']
            a.vlm.chat_json=replay
            result=a._chat(obs,dict(cids=[cid],fid=fid,goal=goal,step=e['source_step'],rgb=raw),
                           'native_cue_appearance','',[])
            assert len([1 for t,_ in a.events if t=='bound_color_adjudication'])<=1
            polls=[v['result'] for t,v in a.events if t=='bound_color_adjudication']
            source=q['parsed_output']
            if polls:
                assert source['verdict']=='REJECT' and source['object_type']=='match' and source['ownership']=='selected'
                assert source['color_relation']=='incompatible' and source['requested_family']=='broad_light_neutral'
                assert result['verdict']=={'accept':'ACCEPT','reject':'REJECT','abstain':'UNCERTAIN'}[polls[0]['decision']]
            out.append(dict(source_action=e['source_step']+1,region=mid,original=source['verdict'],
                            old=e['effective'],new=result['verdict'],color_head=polls[0] if polls else None))
    assert any(r['color_head'] is not None for r in out) and any(r['color_head'] is None for r in out)
    return dict(exact_archived_prompts=len(out),learned_head_invocations=sum(bool(r['color_head']) for r in out),
                paid_calls=0,cases=out,weights_sha256=sha256((HERE/'color_head.json').read_bytes()).hexdigest())


if __name__=='__main__':
    report=verify();audit.write(HERE/'trained_binding.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))
