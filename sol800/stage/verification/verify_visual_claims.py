"""Reconstruct evidence for each claim after inference, including permitted overlaps."""
from pathlib import Path
from collections import Counter
import json,numpy as np,cv2
from test_metric_camera_map import _env_action,_reset_environment,case,environment,evidence,render
from evaluation.main.evaluator import _near_target_ids,_update_claim_quotas,_classify_target_claims
from audit_paid_lamp import digest
here=Path(__file__).resolve().parent.parent
t=here/'trial58';s=here/'supervision';d=t/'output/case58_policy/agent'
def read(p):return json.loads(p.read_bytes())
a=read(t/'executed_actions_private.json')
f=read(t/'actual_feedback_private.json')
truth=read(s/'matched_steps_private.json')
room=read(s/'room_check.json')
official=read(t/'official_episode_private.json') if (t/'official_episode_private.json').exists() else None
n=len(a) if official else min(room['verified'],len(f),len(truth))
r=[json.loads(l) for l in (d/'native_route_private.jsonl').read_text().splitlines() if l.endswith('}')]
r=[e for e in r if e['step']<n]
source={}
for e in r:
    if e['event']=='intent_active':
        row=next((z for z in r if z['event']=='native_proposal' and z.get('cid')==e['candidate'] and z.get('observed_bbox')),None)
        if row:source.setdefault(e['source'],[]).append((e['instance'],row))
targets={}
_,man,b=evidence('native',case(14))
cfg=read(Path(man))['manifest']['arguments']
env,ds,ep=environment(man,b);seen={};quota={};events=[]
def pixels(sem):
    return {int(k):int((sem==int(k)).sum()) for k in ep.target_object_ids if (sem==int(k)).any()}
try:
    _reset_environment(env,ep,ds)
    for i,action in enumerate(a[:n]):
        raw,pose=render(env);sim=env.sim
        if i<len(truth):assert truth[i]['rgb']==digest(raw['rgb']) and action==truth[i]['action']
        if i in source or action==6:
            sem=cv2.resize(raw['semantic'].squeeze().astype('float32'),(518,518),interpolation=cv2.INTER_NEAREST).astype(int)
        for iid,row in source.get(i,[]):
            l,u,bx,by=map(int,row['observed_bbox'])
            x,y=(np.array(row['pixel'])*.518).astype(int).clip(0,517)
            crop=sem[max(0,u):by,max(0,l):bx]
            targets[iid]=dict(internal=iid,candidate=row['cid'],step=i,source_pixels=pixels(crop),
                clicked_id=int(sem[y,x]) if int(sem[y,x]) in map(int,ep.target_object_ids) else None)
        if action==6:
            pos=sim.get_agent_state().position
            near=list(map(int,_near_target_ids(pos,ep.target_object_ids,ep.target_positions,threshold=cfg['threshold'],pathfinder=sim.pathfinder,target_view_points=ep.view_points)))
            _update_claim_quotas(quota,near)
            new,within,over=_classify_target_claims(near,seen,quota)
            review=next((x for x in r if x['step']==i and x['event']=='observed_report_review'),{})
            src=targets.get(review.get('instance'),{})
            current=pixels(sem);support={}
            # Re-locate the input crop by matching its actual pixels in the full review image.
            for path in (d/'vlm_inputs').glob(f'*step-{i}_*observed_report_review_02-*.jpg'):
                patch=next(path.parent.glob(path.name.split('_02-')[0]+'_03-*.jpg'),None)
                if not patch:continue
                img,part=cv2.imread(str(path)),cv2.imread(str(patch))
                _,c,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(img,part,cv2.TM_CCOEFF_NORMED))
                if c>.91 and img.shape[:2]==(518,518):
                    support=pixels(sem[y:y+part.shape[0],x:x+part.shape[1]])
            ids=sorted(set(src.get('source_pixels',{}))&set(support))
            events.append(dict(step=i,near=near,new=new,allowed=within,over=over,fp=len(over) if near else 1,
                source=src,report_frame=current,report_crop=support,dual_view_ids=ids))
        if action in (1,2,3,4,5):env.step(_env_action(action))
        if i<len(f):
            assert digest(sim.get_sensor_observations()['rgb'])==f[i]['post_rgb']
            assert np.allclose(f[i]['post_pose'][0],sim.get_agent_state().position)
finally:env.close()
results=dict(issued=len(a),verified=n,unverified=len(a)-n,events=events,
    reached=sorted({int(k) for row in events for k in row['new']}),false_positive=sum(row['fp'] for row in events),
    over_quota=sum(len(row['over']) for row in events),within_quota_only=sum(not row['new'] and bool(row['allowed']) and not row['over'] for row in events),
    rooms=room['segments'],turns=a[:n].count(2)+a[:n].count(3),forward=a[:n].count(1),tilt=a[:n].count(4)+a[:n].count(5),
    review_steps=len({e['step'] for e in r if e['event']=='relook_budget_action'}),counts=dict(Counter(e['event'] for e in r if e['event'].startswith(('passage_','obstacle_forward_prevented','exploration_branch_resumed','room_exit_approach')))))
if official:
    assert sorted(official['reached_targets'])==results['reached'] and official['false_positive_count']==results['false_positive']
    results['episode']={k:official.get(k) for k in ('steps_taken','success','precision','recall','failure_reason','required_target_count','true_positive_count','false_positive_count','finish_count')}
else:results['halt']=read(s/'halt.json')['reason'] if (s/'halt.json').exists() else 'unfinished'
(here/'verification'/f'visual_report_{n}.json').write_text(json.dumps(results,indent=2,default=int))
print(json.dumps(results,default=int))
