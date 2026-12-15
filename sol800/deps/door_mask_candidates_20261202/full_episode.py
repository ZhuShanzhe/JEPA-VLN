"""Evaluate from the official start, then independently replay the executed actions."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'door_confidence_20261202'),str(ROOT/'revisit_breakpoints_20261201')]
from branch import case,evidence,put
from evaluation.main.evaluator import evaluate


def metrics(ep):
    return dict(steps=ep['steps_taken'],budget=ep['max_steps_budget'],required=ep['required_target_count'],
                unique_credited=len(ep['reached_targets']),reports=len(ep['report_events']),
                false_positives=ep['false_positive_count'],repetitions=ep['repeat_report_count'],
                success=bool(ep['success']),mode=ep['target_mode'])


def run(out):
    from types import SimpleNamespace
    from evaluation.main import run_eval
    _,archive,ep=evidence('fixed_jepa',case(32))
    cfg=json.loads(archive.read_bytes())['manifest']['arguments']
    assert cfg['threshold']==.25 and cfg['action_protocol']=='goat' and cfg['instruction_policy']=='first'
    scene_group=Path(cfg['dataset_dir'])/ep['episode_id'].split('_ep')[0]
    ds=run_eval.load_custom_dataset(*(str(scene_group/(k+'.json')) for k in ('episodes','queries','goals')),goal_type=cfg['goal_type'])
    item,=[e for e in ds if e.episode_id==ep['episode_id']]
    ds.episodes=[item]
    settings=run_eval.load_habitat_config(cfg['config'])
    run_eval.configure_hm3d_scene_root(settings,Path(cfg['scene_root']))
    run_eval.attach_resolved_scene_paths(ds,Path(cfg['scene_root']))
    from habitat.config import read_write
    with read_write(settings.habitat.simulator):
        settings.habitat.simulator.scene=item.scene_id
    env=run_eval.Env(settings)
    try:
        args=SimpleNamespace(**{'log_actions':False,'log_action_limit':100,'save_api_images_dir':None,**cfg})
        policy=run_eval.make_agent('candidate_agent:MaskCandidateAgent',env.action_space,args)
        try:
            e,=evaluate(env,ds,policy,**{k:cfg[k] for k in ('max_steps','threshold','instruction_policy','seed',
                              'action_protocol','max_steps_per_target','episode_timeout_seconds','pool_match_threshold')})['episodes']
            billed_decisions=sum(row['decision_origin']=='vlm' for row in policy._paper_decisions)
        finally:
            run_eval._close_policy(policy)
    finally:
        env.close()
    assert not e['timed_out'] and e['paper']['status']=='ok' and e['episode_id']==ep['episode_id']
    summary=metrics(e)
    assert summary['budget']==300 and summary['required']==3
    actions=[s['action'] for s in e['paper']['steps']]
    assert len(actions)==summary['steps']
    put(out/'executed_actions_private.json',actions)
    put(out/'branch.json',dict(accepted=True,gpt_decisions=billed_decisions,metrics=summary))


def audit(diagnostic=False):
    import numpy as np
    from audit_live import RecordedActions,environment
    from evaluation.main.evaluator import _near_target_ids
    from summary_closed import run_data
    from hashlib import sha256
    candidates = (HERE/'trials/full').glob('*/quarantine.json' if diagnostic else '*/accepted.json')
    receipt, = [p for p in candidates if p.with_name('executed_actions_private.json').is_file()]
    data=receipt.with_name('branch.json').read_bytes()
    attestation = json.loads(receipt.read_bytes())
    if diagnostic:
        assert attestation['included_in_scores'] is False and not receipt.with_name('accepted.json').exists()
    else:
        assert attestation['result_sha']==sha256(data).hexdigest()
    recorded=json.loads(data)['metrics']
    _,path,ep=evidence('fixed_jepa',case(32))
    actions=json.loads(receipt.with_name('executed_actions_private.json').read_bytes())
    env,ds,item=environment(path,ep)
    visible_at_report={}
    observed_by_report={}
    failed_steps = []
    if diagnostic:
        traces = []
        for trace in (ROOT/'mapping_runtime/runs').glob('breakpoint_*/agent/action_trace.jsonl'):
            if abs(trace.stat().st_mtime-receipt.with_name('executed_actions_private.json').stat().st_mtime)>1200:
                continue
            rows = [json.loads(line) for line in trace.read_bytes().splitlines()]
            if [r['actual_action']['id'] for r in rows] == actions and all(r['step']==i for i,r in enumerate(rows)):
                traces.append(trace.parent)
        agent, = traces
        vlm = [json.loads(line) for line in (agent/'vlm_calls.jsonl').read_bytes().splitlines()]
        failed_steps = sorted({r['context']['step']+1 for r in vlm if not r['ok'] and r['kind']=='decision'})
        assert failed_steps and '502 Server Error' in receipt.with_name('run.log').read_text(errors='replace')
        log_rows = [json.loads(line) for line in (agent/'persistent_revisit.jsonl').read_bytes().splitlines()]
    else:
        _, log_rows = run_data(HERE/'trials/full')
    boxes_by_step = {}
    for row in log_rows:
        if row['event'] == 'door_mask_depth':
            boxes_by_step.setdefault(row['source_step'], set()).update(tuple(b) for b in row['regions'])
    opportunities = {
        int(target): dict(visible_steps=0, in_range_steps=0, visible_in_range_steps=0,
                          majority_target_box_steps=0)
        for target in item.target_object_ids
    }
    class ReplayWithVisibility(RecordedActions):
        def act(self,obs):
            action=super().act(obs)
            labels=np.squeeze(env.sim.get_sensor_observations()['semantic'])
            counts={int(target):int(np.count_nonzero(labels==int(target))) for target in item.target_object_ids}
            position = env.sim.get_agent(0).get_state().position
            near = set(_near_target_ids(position, item.target_object_ids, item.target_positions,
                                        .25, env.sim.pathfinder, item.view_points))
            height, width = labels.shape
            crops = []
            for box in boxes_by_step.get(obs.step_count, ()):
                left, top, right, bottom = np.rint(np.asarray(box)*[width,height,width,height]/518).astype(int)
                crop = labels[max(0,top):min(height,bottom),max(0,left):min(width,right)]
                if crop.size:
                    crops.append(crop)
            for target, pixels in counts.items():
                visible = pixels >= 103
                in_range = target in near
                opportunities[target]['visible_steps'] += int(visible)
                opportunities[target]['in_range_steps'] += int(in_range)
                opportunities[target]['visible_in_range_steps'] += int(visible and in_range)
                opportunities[target]['majority_target_box_steps'] += int(
                    any(np.count_nonzero(crop == target) > crop.size/2 for crop in crops))
            if action==6:
                visible_at_report[obs.step_count]={key for key,n in counts.items() if n>0}
                observed_by_report[obs.step_count]={key for key,s in opportunities.items() if s['visible_steps']>0}
            return action
    policy=ReplayWithVisibility(actions)
    try:
        replayed,=evaluate(env,ds,policy,max_steps=500,threshold=.25,action_protocol='goat',instruction_policy='first',seed=0)['episodes']
    finally:
        env.close()
    assert policy.index==len(actions) and recorded==metrics(replayed)
    assert [s['action'] for s in replayed['paper']['steps']]==actions
    native=evidence('native',case(32))[2]
    reports=[dict(action_number=e['step']+1,new=len(e['new_targets']),
                  new_visible=len(set(e['new_targets'])&visible_at_report[e['step']]),
                  new_observed_by_report=len(set(e['new_targets'])&observed_by_report[e['step']]),
                  over_quota=len(e.get('over_quota_targets',[])),
                  outside_range=not bool(e['near_targets']))
             for e in replayed['report_events']]
    credited = {int(target) for event in replayed['report_events'] for target in event['new_targets']}
    assert len(credited) == recorded['unique_credited']
    per_target = [dict(**stats, officially_credited=target in credited)
                  for target, stats in opportunities.items()]
    summary=dict(corrected=recorded,original=metrics(native),independent_replay=True,
                 targets_visible_during_run=sum(s['visible_steps']>0 for s in per_target),
                 target_visibility_min_pixels=103, target_opportunities=per_target, report_evidence=reports,
                 termination={label: dict(finished_by_agent=episode['finished_by_agent'],
                                          failure_reason=episode['failure_reason'])
                              for label,episode in [('corrected',replayed),('original',native)]},
                 eligible_for_clean_comparison=not diagnostic, failed_decision_action_numbers=failed_steps,
                 verified_provider_calls=attestation.get('verified_provider_calls'))
    put(HERE/'full_results.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    if sys.argv[1:] in (['audit'],['audit-diagnostic']):
        audit(diagnostic=sys.argv[1]=='audit-diagnostic')
    else:
        run(Path(sys.argv[1]))
