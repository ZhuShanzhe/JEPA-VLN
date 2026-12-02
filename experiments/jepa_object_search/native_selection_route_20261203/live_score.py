"""Official evaluator on the recorded actions. Semantic labels are read here only."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_cue_schedule_20261202'))
import live_audit as prior
from evaluation.main.evaluator import _repeated_report_count, _update_claim_quotas


def small(rgb):
    return cv2.resize(rgb[...,:3],(48,48),interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    receipt,=(HERE/'trials/native_route').glob('*/accepted.json')
    folder=receipt.parent
    attested=prior.read(receipt)
    assert hashlib.sha256((folder/'branch.json').read_bytes()).hexdigest()==attested['result_sha']
    branch=prior.read(folder/'branch.json')
    cut=branch['cut']
    assert cut==228 and branch['budget']==28
    actions=prior.read(folder/'executed_actions_private.json')
    old=prior.read(ROOT/'instance_view_prediction_20261202/live_instance_mask_handoff_result.json')
    assert old['state']==branch['state']
    assert actions[:cut]==prior.source()[0][:cut] and actions[cut:]==[r['action'] for r in branch['events']]
    side=prior.read(folder/'mapper/mapper_process.json')['run']
    mapper=ROOT/'mapping_runtime/runs'/side/'mapping'
    evidence=prior.read(folder/'decision_evidence_private.json')
    records=prior.read(folder/'mask_recovery_private.json')
    with np.load(folder/'recovered_native_masks_private.npz') as archive:
        masks={k:archive[k] for k in archive.files}
    tools=Counter()
    submitted=defaultdict(set)
    proposals_at=defaultdict(set)
    commits=Counter()
    for decision in evidence['decisions']:
        for t in decision['tools']:
            req=t['request']
            name=req.get('name','missing')
            tools[name]+=1
            if name=='propose_candidates':
                result=t.get('response',{}).get('result') or {}
                if result.get('frame_id') is not None:
                    proposals_at[int(result['frame_id'])].add(decision['step']+1)
            if name=='pick_segment':
                for mid in req.get('mask_ids',[]):
                    submitted[(int(req['frame_id']),int(mid))].add(decision['step']+1)
            if name=='commit_candidates':
                for review in req.get('reviews',[]):
                    commits[str(review.get('verdict','missing'))]+=1
    byframe=defaultdict(list)
    for rec in records:
        byframe[rec['frame']].append(rec)
    # A queued proposal can refer to a frame captured before the checkpoint.
    # Independently bind it to the actual reproduced image, never the frame ID as an action index.
    camera={}
    closest={}
    for fid in byframe:
        p=mapper/'keyframes'/f'frame_{fid:06d}.png'
        if p.exists():
            camera[fid]=small(cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB))
    _,path,ep=prior.evidence('fixed_jepa',prior.case(32))
    env,ds,item=prior.environment(path,ep)
    target_b=int(item.target_object_ids[4])
    visible=[];near_visible=[]
    class Observer(prior.RecordedActions):
        def act(self,obs):
            step=int(obs.step_count)
            rgb=small(np.asarray(obs.rgb))
            semantic=None
            if cut<=step<len(actions):
                semantic=np.squeeze(env.sim.get_sensor_observations()['semantic'])
                if np.count_nonzero(semantic==target_b)>=103:
                    visible.append(step+1)
                    near=prior._near_target_ids(env.sim.get_agent_state().position,item.target_object_ids,
                        item.target_positions,.25,env.sim.pathfinder,item.view_points)
                    if target_b in near:near_visible.append(step+1)
            for fid,im in camera.items():
                eligible=[a for rec in byframe[fid] for a in submitted[(fid,rec['mask_id'])]]+list(proposals_at[fid])
                if step>=len(actions) or (eligible and step+1>max(eligible)):
                    continue
                mae=float(np.abs(rgb-im).mean())
                if mae>=closest.get(fid,(float('inf'),))[0]:
                    continue
                if semantic is None:semantic=np.squeeze(env.sim.get_sensor_observations()['semantic'])
                closest[fid]=(mae,step+1,semantic.copy())
            return super().act(obs)
    replay=Observer(actions if actions[-1] in (0,9) else actions+[9])
    try:
        result,=prior.evaluate(env,ds,replay,max_steps=300,threshold=.25,
            action_protocol='goat',instruction_policy='first',seed=0)['episodes']
        categories={int(o.id.rsplit('_',1)[-1]):o.category.name() for o in env.sim.semantic_scene.objects
                    if o is not None and o.category is not None and o.id.rsplit('_',1)[-1].isdigit()}
    finally:
        env.close()
    assert not result['timed_out']
    assert [r['action'] for r in result['paper']['steps'][:len(actions)]]==actions
    prefix=[r for r in result['report_events'] if r['step']<cut]
    assert [(r['step']+1,len(r['new_targets'])) for r in prefix]==[(170,1),(214,1)]
    quotas={int(k):int(v) for k,v in (item.target_cluster_sizes or {}).items()}
    for r in prefix:
        _update_claim_quotas(quotas,r['near_targets'])
    before_repeats=_repeated_report_count([i for r in prefix for i in r['near_targets']],quotas)
    for r in result['report_events']:
        if r['step']>=cut:
            _update_claim_quotas(quotas,r['near_targets'])
    assert quotas=={int(k):int(v) for k,v in result['paper']['final_claim_quotas'].items()}
    assert _repeated_report_count([i for r in result['report_events'] for i in r['near_targets']],quotas)==result['repeat_report_count']
    initial={int(v) for r in prefix for v in r['new_targets']}
    assert len(initial)==2 and target_b not in initial
    subsequent=[r for r in result['report_events'] if r['step']>=cut]
    if not subsequent:
        assert before_repeats==int(result['repeat_report_count'])
    target_ids=list(map(int,item.target_object_ids))
    reports=[dict(action=r['step']+1,added_ordinals=[target_ids.index(int(v))+1 for v in r['new_targets']],
        false=bool(r['is_false_positive']),over_quota=bool(r.get('over_quota_targets'))) for r in subsequent]
    mask_rows=[]
    selected_categories=[]
    proposal_support=defaultdict(list)
    online_route=ROOT/'mapping_runtime/runs'/attested['run_id']/'agent/native_route_private.jsonl'
    route_events=[r for r in prior.rows(online_route) if cut<=r.get('step',-1)<len(actions)] if online_route.is_file() else []
    chosen=[r for r in route_events if r['event']=='route_chosen']
    applied=[r for r in route_events if r['event']=='action_applied']
    for r in applied:
        assert actions[r['step']]==r['action'], 'executed action differs from policy log'
    assert all(any(c['step']==a['step'] and c['actions'][0]==a['action'] for c in chosen) for a in applied)
    identifications=defaultdict(list)
    for r in [*evidence['proposals'],*evidence['observations']]:
        if r.get('frame_id') and r.get('bbox') and r.get('candidate_id'):
            identifications[(r['frame_id'],tuple(map(int,r['bbox'])))].append(r['candidate_id'])
    for r in records:
        fid=r['frame']; mid=r['mask_id']; key=f'{fid}_{mid}'
        row=dict(request_actions=sorted(submitted[(fid,mid)]),requested=r['requested'],native_mapper_called=r['invoked'],executed=r['executed'],
            sam_verification=r['verification'])
        if 'box' in r:
            cids=set(identifications.get((fid,tuple(r['box'])),()))
            row.update(recorded_observation=any(bool(o['candidate_id'] in cids) and o['oid']>6 for o in evidence['observations']),
                       JEPA_route_chosen=any(c.get('cid') in cids for c in chosen))
        if key in masks and fid in closest:
            mae,action,semantic=closest[fid]
            row.update(source_action=action,rgb_mae=round(mae,4))
            if mae<=3:
                h,w=semantic.shape
                pixels=cv2.resize(masks[key],(w,h),interpolation=cv2.INTER_NEAREST)>0
                ids,n=np.unique(semantic[pixels],return_counts=True)
                if len(ids):
                    major=int(ids[np.argmax(n)])
                    bmask=semantic==target_b
                    intersection=int(np.count_nonzero(bmask & pixels))
                    union=int(np.count_nonzero(bmask | pixels))
                    if r['requested'] or r['invoked']:
                        selected_categories.append(dict(source_action=action,request_actions=row['request_actions'],
                            dominant_category=categories.get(major),dominant_fraction=round(float(max(n)/pixels.sum()),4),
                            fractions_by_target_ordinal=[round(float(np.count_nonzero(semantic[pixels]==v)/pixels.sum()),4) for v in target_ids],
                            dominant_is_previously_credited=major in initial and max(n)>.5*pixels.sum()))
                    row.update(B_fraction=round(float(intersection/pixels.sum()),4),B_IoU=round(intersection/union,4),
                        majority_target_ordinal=target_ids.index(major)+1 if major in target_ids and max(n)>.5*pixels.sum() else None)
        if r['offered']:
            proposal_support[fid].append(row)
        if r['requested'] or r['invoked'] or r['executed']:
            mask_rows.append(row)
    added={v for r in reports for v in r['added_ordinals']}
    output=dict(arm='native_route',cut=cut,budget=28,actions_executed=len(actions)-cut,
        terminal_request=actions[-1] in (0,9),initial_credit=len(initial),correct_new=len(added),
        correct_final=len(initial)+len(added),B_new=5 in added,official_reports=reports,
        false_reports=sum(r['false'] for r in reports),initial_repeated_reports=before_repeats,
        repeated_reports=int(result['repeat_report_count'])-before_repeats,
        success=bool(result['success']),verified_provider_calls=attested['verified_provider_calls'],
        visible_B_actions=visible,B_visible_and_in_range=near_visible,real_decisions=len(evidence['decisions']),
        decision_origins=dict(Counter(d['decision_origin'] for d in evidence['decisions'])),
        tools=dict(tools),commit_verdicts=dict(commits),native_masks=mask_rows,
        offered_frames=[dict(propose_actions=sorted(proposals_at[fid]),offered=len(rows),
            aligned=sum('B_IoU' in v for v in rows),best_B_IoU=max((v['B_IoU'] for v in rows if 'B_IoU' in v),default=None))
            for fid,rows in sorted(proposal_support.items())],
        JEPA_route_chosen=len(chosen),JEPA_actions_applied=len(applied),route_fallbacks=dict(Counter(
            r.get('reason') for r in route_events if r['event']=='route_fallback')),
        newly_recorded_observations=sum(r['oid']>6 for r in evidence['observations']),
        newly_created_instances=sum(n['iid']>2 for n in evidence['nodes']),
        policy_state_matched_predecessor=True)
    prior.put(HERE/'live_native_route_result.json',output)
    prior.put(HERE/'live_native_mask_categories.json',dict(initial_credit_ordinals=sorted(target_ids.index(v)+1 for v in initial),
        selected=selected_categories))
    print(json.dumps(output))


if __name__=='__main__':
    main()
