"""Score the paid clip's actions with the release evaluator; export aggregates only."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/d) for d in ('door_positive_report_20261202','revisit_breakpoints_20261201')]
from replay_positive import environment, replay, _env_action, _reset_environment, HabitatSimActions
from branch import case, evidence, put
from summary_closed import STATE_FIELDS, run_data
from evaluation.main.evaluator import evaluate


class RecordedActions:
    _benchmark_observation_api=True

    def __init__(self,actions):
        self.actions=actions
        self.index=0

    def act(self,obs):
        assert self.index==obs.step_count
        action=self.actions[self.index]
        self.index+=1
        return action


def candidate_evidence(archive,episode,actions,logs):
    steps={r['step'] for r in logs if r['event'] in ('door_confidence_review_armed','door_confidence_review_vote')}
    boxes={r['source_step']:r['regions'] for r in logs if r['event']=='door_mask_depth' and r['source_step'] in steps}
    env,ds,item=environment(archive,episode)
    result={}
    try:
        _reset_environment(env,item,ds)
        for t,action in enumerate(actions):
            if t in boxes:
                mask=np.squeeze(env.sim.get_sensor_observations()['semantic'])
                h,w=mask.shape
                stats=[]
                for l,u,r,b in boxes[t]:
                    patch=mask[round(u*h/518):round(b*h/518),round(l*w/518):round(r*w/518)]
                    stats.append(dict(width_px=round(r-l),height_px=round(b-u),
                                      clears_color_size=min(b-u,r-l)>=36 and (b-u)*(r-l)>=.012*518**2,
                                      target_fraction=round(float(np.isin(patch,item.target_object_ids).mean()),4)))
                result[str(t+1)]=stats
            if action in (1,2,3):
                env.sim.get_agent(0).act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
    finally:
        env.close()
    return result


def main(panel=None,previous_panel=None,output=HERE):
    panel=panel or HERE/'trials/confidence_tiers'
    run,logs=run_data(panel)
    previous,_=run_data(previous_panel or ROOT/'door_second_view_20261202/trials/second_view')
    assert run['cut']==previous['cut']==11 and len(run['events'])==28
    different=[k for k in STATE_FIELDS if run['state'][k]!=previous['state'][k]]
    assert not different, different
    cut=run['cut']
    _,archive,episode=evidence('fixed_jepa',case(32))
    actions=[r['action'] for r in episode['paper']['steps'][:cut]+run['events']]
    env,ds,item=environment(archive,episode)
    # 9 explicitly finishes the replay after the window. It cannot create report credit.
    policy=RecordedActions(actions+[9])
    try:
        result,=evaluate(env,ds,policy,max_steps=300,threshold=.25,action_protocol='goat',
                         instruction_policy='first',seed=0)['episodes']
    finally:
        env.close()
    assert len(actions)<=policy.index<=len(actions)+1 and not result['timed_out']
    assert [s['action'] for s in result['paper']['steps'][:len(actions)]]==actions
    reports=[r for r in result['report_events'] if r['step']>=cut]
    check=replay(run,verify_scoring=True)
    new=sum(len(r['new_targets']) for r in reports)
    assert new==check['independently_counted_new'] and len(reports)==len(check['all_reports'])
    active=[r for r in logs if cut<=r.get('step',-1)<cut+len(run['events'])]
    scores=[r for r in active if r.get('event')=='door_confidence_scores']
    assert all(r['high']==.905 for r in scores)
    def numeric(items):
        for item in items:
            if isinstance(item,list):
                yield from numeric(item)
            elif isinstance(item,(float,int)):
                yield item
    vals=list(numeric([r['scores'] for r in scores]))
    unique_false=sum(bool(r['is_false_positive']) for r in reports)
    repeat=sum(bool(r.get('over_quota_targets')) for r in reports)
    native=evidence('native',case(32))[2]
    matching_state=dict(first_action=cut+1,actions=len(run['events']),registered_at_start=len(run['state']['instance_ids']),
                        reports_at_start=run['state']['history_claims'],same_start=True)
    receipt,=panel.glob('*/accepted.json')
    summary=dict(**matching_state,verified_provider_calls=json.loads(receipt.read_text())['verified_provider_calls'],
                 official_reports=len(reports),official_new=new,false_report_events=unique_false,over_quota_events=repeat,
                 independent_replay_new=check['independently_counted_new'],
                 visible_and_in_range_steps=sum(r['joint']>0 for r in run['events']),
                 credited_with_pixels=sum(r['credited_with_pixels'] for r in run['events']),
                 required_count=result['required_target_count'],proceed_to_full=new>0 and not unique_false and not repeat,
                 model_events=dict(Counter(r['event'] for r in active if r['event'].startswith('door_'))),
                 matcher_calls=len(scores),highest_pair_score=max(vals,default=None),
                 nominated=sum(r['nominated'] for r in scores),
                 old_clip_new=sum(r['new'] for r in previous['events']),
                 original_full=dict(steps=native['steps_taken'],unique_credited=len(native['reached_targets']),
                                    success=native['success']))
    put(output/'live_clip_results.json',summary)
    votes=[{k:r[k] for k in ('score','decision','aggregate','views')} for r in active if r['event']=='door_confidence_review_vote']
    reasons=Counter(r['reason'] for r in active if r['event']=='door_color_review_hold')
    put(output/'live_clip_evidence.json',dict(candidate_boxes=candidate_evidence(archive,episode,actions,active),
                                           votes=votes,color_holds=dict(reasons)))
    print(json.dumps(summary))


if __name__=='__main__':
    main()
