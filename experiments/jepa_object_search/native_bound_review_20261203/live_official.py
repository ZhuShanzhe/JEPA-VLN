"""Replay real actions with official scoring. Archive labels only after the live trial ends."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_cue_schedule_20261202'))
import live_audit as history
from evaluation.main.evaluator import _repeated_report_count,_update_claim_quotas


def main():
    os.umask(0o077)
    quarantine=sys.argv[1:]==['--quarantine']
    assert quarantine or not sys.argv[1:]
    receipt,=(HERE/'trials/bound_review').glob('*/quarantine.json' if quarantine else '*/accepted.json')
    folder=receipt.parent
    if quarantine:
        assert history.read(receipt)['included_in_scores']==False and not receipt.with_name('accepted.json').exists()
        saved=history.read(folder/'executed_actions_private.json')
        dirs=[]
        for path in (ROOT/'mapping_runtime/runs').glob('breakpoint_*/agent/action_trace.jsonl'):
            if abs(path.stat().st_mtime-(folder/'branch.json').stat().st_mtime)<600:
                trace=history.rows(path)
                if [v['actual_action']['id'] for v in trace]==saved:dirs.append(path.parents[1])
        directory,=dirs
        accepted=dict(run_id=directory.name,result_sha=hashlib.sha256((folder/'branch.json').read_bytes()).hexdigest(),
                      verified_provider_calls=None)
    else:
        accepted=history.read(receipt)
    assert hashlib.sha256((folder/'branch.json').read_bytes()).hexdigest()==accepted['result_sha']
    branch=history.read(folder/'branch.json')
    actions=history.read(folder/'executed_actions_private.json')
    cut=branch['cut']
    assert cut==228 and branch['budget']==28 and 0<len(actions)-cut<=28
    original=history.source()[0]
    assert actions[:cut]==original[:cut] and actions[cut:]==[r['action'] for r in branch['events']]
    prev_receipt,=(ROOT/'native_color_hold_20261203/trials/color_hold').glob('*/accepted.json')
    assert history.read(prev_receipt.with_name('restored_private.json'))==branch['state']
    private=ROOT/'mapping_runtime/runs'/accepted['run_id']/'agent'
    private_log=private/'native_route_private.jsonl'
    events=[x for x in history.rows(private_log) if cut<=x['step']<len(actions)] if private_log.is_file() else []
    evidence=history.read(folder/'decision_evidence_private.json')
    chosen=[x for x in events if x['event']=='route_chosen']
    applied=[x for x in events if x['event']=='action_applied']
    for x in applied:
        assert actions[x['step']]==x['action']
        assert any(c['step']==x['step'] and c['actions'][0]==x['action'] for c in chosen)
    _,path,ep=history.evidence('fixed_jepa',history.case(32))
    env,dataset,item=history.environment(path,ep)
    ids=list(map(int,item.target_object_ids))
    hashes=[]; thumbs=[]; labels=[]; areas=[]; near=[]; visible=[]; poses={}

    class Observer(history.RecordedActions):
        def act(self,obs):
            step=int(obs.step_count)
            if step>=cut:
                st=env.sim.get_agent_state()
                poses[step]=(np.asarray(st.position,dtype=float).copy(),st.rotation)
            if step<len(actions):
                assert step==len(hashes)
                rgb=np.ascontiguousarray(np.asarray(obs.rgb)[...,:3])
                hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
                thumbs.append(cv2.resize(rgb,(48,48),interpolation=cv2.INTER_AREA))
                seg=np.squeeze(env.sim.get_sensor_observations()['semantic'])
                # HM3D may render unknown pixels as -1; reserve uint16 65535 for these.
                assert seg.min()>=-1 and (seg.max()<65535 or np.issubdtype(seg.dtype,np.unsignedinteger))
                small=cv2.resize(seg.astype(np.int32),(518,518),interpolation=cv2.INTER_NEAREST)
                labels.append(np.where((small>=0)&(small<65535),small,65535).astype(np.uint16))
                if step>=cut:
                    count=np.count_nonzero(seg==ids[4]);areas.append(float(count/seg.size))
                    if count>=103:
                        visible.append(step+1)
                        n=history._near_target_ids(env.sim.get_agent_state().position,item.target_object_ids,
                            item.target_positions,.25,env.sim.pathfinder,item.view_points)
                        if ids[4] in n:
                            near.append(step+1)
            return super().act(obs)

    replay=Observer(actions if actions[-1] in (0,9) else actions+[9])
    try:
        result,=history.evaluate(env,dataset,replay,max_steps=300,threshold=.25,action_protocol='goat',
            instruction_policy='first',seed=0)['episodes']
        categories={int(str(o.id).rsplit('_',1)[-1]):o.category.name() for o in env.sim.semantic_scene.objects
                    if o is not None and o.category is not None and str(o.id).rsplit('_',1)[-1].isdigit()}
    finally:
        env.close()
    assert not result['timed_out'] and [r['action'] for r in result['paper']['steps'][:len(actions)]]==actions
    assert len(hashes)==len(actions)
    cache=folder/'attribution_views_private.npz'
    if not cache.exists():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as t:
            numbers=np.arange(1,len(actions)+1)
            np.savez_compressed(t,actions=numbers,semantic_actions=numbers,thumbnail=np.stack(thumbs),semantic=np.stack(labels))
        os.replace(t.name,cache)
    history.put(folder/'attribution_meta_private.json',dict(rgb_sha256=hashes,semantic_categories=categories,
        target_ids=ids,semantic_size=[518,518],unknown_semantic_value=65535,action_numbering='one_based_pre_action'))
    prefix=[r for r in result['report_events'] if r['step']<cut]
    assert [(r['step']+1,len(r['new_targets'])) for r in prefix]==[(170,1),(214,1)]
    known={int(v) for r in prefix for v in r['new_targets']}
    assert len(known)==2 and ids[4] not in known
    quotas={int(k):int(v) for k,v in (item.target_cluster_sizes or {}).items()}
    for r in prefix:
        _update_claim_quotas(quotas,r['near_targets'])
    before=_repeated_report_count([i for r in prefix for i in r['near_targets']],quotas)
    subsequent=[r for r in result['report_events'] if r['step']>=cut]
    for r in subsequent:
        _update_claim_quotas(quotas,r['near_targets'])
    assert quotas=={int(k):int(v) for k,v in result['paper']['final_claim_quotas'].items()}
    total=_repeated_report_count([i for r in result['report_events'] for i in r['near_targets']],quotas)
    assert total==int(result['repeat_report_count'])
    rows=[dict(action=r['step']+1,added=[ids.index(int(v))+1 for v in r['new_targets']],
        near_ordinals=[ids.index(int(v))+1 for v in r['near_targets']],
        B_fraction_in_report_frame=areas[r['step']-cut],
        false=bool(r['is_false_positive']),over_quota=bool(r.get('over_quota_targets'))) for r in subsequent]
    issued=[]
    for a in applied:
        step=a['step']
        row=dict(action_number=step+1,command=int(a['action']),B_image_fraction_before=areas[step-cut],
            B_visible_in_range_before=step+1 in near)
        if step+1<len(actions):
            row.update(B_image_fraction_after=areas[step+1-cut],B_visible_in_range_after=step+2 in near)
        if step in poses and step+1 in poses:
            p,q=poses[step];end,rot=poses[step+1]
            half=float(np.clip(abs((q.conjugate()*rot).real),0,1))
            row.update(displacement_m=round(float(np.linalg.norm(end-p)),4),
                       rotation_deg=round(float(2*np.degrees(np.arccos(half))),3))
        issued.append(row)
    added={v for r in rows for v in r['added']}
    calls=history.rows(private/'vlm_calls.jsonl')
    out=dict(arm='bound_review',cut=cut,budget=28,actions_executed=len(actions)-cut,
        native_end=actions[-1] in (0,9),initial_credit=len(known),correct_new=len(added),
        correct_final=len(known)+len(added),B_new=5 in added,official_reports=rows,success=bool(result['success']),
        false_reports=sum(r['false'] for r in rows),initial_repeats=before,repeated_reports=total-before,
        visible_B_actions=visible,B_visible_and_in_range=near,
        B_max_image_fraction=max(areas,default=0),B_at_least_one_percent=sum(a>=.01 for a in areas),
        B_at_least_five_percent=sum(a>=.05 for a in areas),
        verified_provider_calls=accepted['verified_provider_calls'],decision_origins=dict(Counter(
            d['decision_origin'] for d in evidence['decisions'])),
        native_decision_tools=dict(Counter(t['request'].get('name','missing') for d in evidence['decisions'] for t in d['tools'])),
        auxiliary_events=dict(Counter(r['event'] for r in events if r['event'].startswith(('cue_','color_','held_','hold_','appearance_','surface_','consensus_','dispatch_','pending_','identity_','memory_','consistent_','bound_')))),
        auxiliary_model_calls=dict(Counter(r['kind'] for r in calls if r['kind'] not in ('healthcheck','decision'))),
        route_fallbacks=dict(Counter(r.get('reason') for r in events if r['event']=='route_fallback')),
        JEPA_worker_calls=sum(r['event']=='held_worker_call' for r in events),
        JEPA_worker_replies=sum(r['event']=='held_worker_reply' for r in events),
        JEPA_route_chosen=len(chosen),JEPA_actions_applied=len(applied),
        JEPA_executed_motion=issued,
        new_native_observations=sum(r['oid']>6 for r in evidence['observations']),
        new_native_instances=sum(n['iid']>2 for n in evidence['nodes']))
    if quarantine:
        out.update(included_in_scores=False,reason='gateway_outcome_unknown_followed_by_same_request_success')
    history.put(HERE/('diagnostic_official_result.json' if quarantine else 'official_result.json'),out)
    print(json.dumps(out))


if __name__=='__main__':main()
