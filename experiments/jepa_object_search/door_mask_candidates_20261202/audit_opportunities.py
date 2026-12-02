"""Locate missed visible-and-in-range doors using the 300 recorded actions and official scorer."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'door_confidence_20261202'))
from audit_live import RecordedActions, case, environment, evaluate, evidence
from evaluation.main.evaluator import _near_target_ids
from full_episode import metrics


def main():
    os.umask(0o077)
    result = json.loads((HERE/'full_results.json').read_bytes())
    action_file, = (HERE/'trials/full').glob('*/executed_actions_private.json')
    actions = json.loads(action_file.read_bytes())
    assert len(actions) == result['corrected']['steps'] == 300
    _, archive, ep = evidence('fixed_jepa', case(32))
    env, dataset, item = environment(archive, ep)
    missing = {int(oid):i+1 for i,(oid,s) in enumerate(zip(item.target_object_ids,result['target_opportunities']))
               if not s['officially_credited'] and s['visible_in_range_steps']>0}
    private = HERE/'private_opportunity_frames'
    private.mkdir(exist_ok=True)
    opportunities = []

    class OpportunityReplay(RecordedActions):
        def act(self, obs):
            t = obs.step_count
            a = super().act(obs)
            rgb = np.asarray(obs.rgb)[...,:3]
            position = env.sim.get_agent(0).get_state().position
            near = _near_target_ids(position,item.target_object_ids,item.target_positions,.25,
                                    env.sim.pathfinder,item.view_points)
            eligible = set(near) & set(missing)
            if not eligible:
                return a
            labels = np.squeeze(env.sim.get_sensor_observations()['semantic'])
            for oid in sorted(eligible):
                y,x = np.where(labels == oid)
                if len(x) < result['target_visibility_min_pixels']:
                    continue
                h,w = labels.shape
                number = t+1
                box = [int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
                opportunities.append(dict(action_number=number,target_ordinal=missing[oid],
                                          visible_pixels=len(x),frame_size=[w,h],target_pixel_box=box,
                                          action_id=a))
                mask = np.uint8(labels == oid)*255
                assert cv2.imwrite(str(private/f'{number}_rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                assert cv2.imwrite(str(private/f'{number}_target_{missing[oid]}.png'),mask)
            return a
    try:
        policy = OpportunityReplay(actions)
        e, = evaluate(env,dataset,policy,max_steps=500,threshold=.25,action_protocol='goat',
                      instruction_policy='first',seed=0)['episodes']
    finally:
        env.close()
    assert policy.index==300 and [s['action'] for s in e['paper']['steps']]==actions
    assert metrics(e)==result['corrected']
    assert all(int(t) not in set(e['reached_targets']) for t in missing)
    assert sorted(sum(r['target_ordinal']==ord_ for r in opportunities) for ord_ in missing.values())==[3,3]
    summary=dict(opportunities=opportunities,official=metrics(e),
                 all_required_found_step=e['all_required_found_step'],finished_by_agent=e['finished_by_agent'],
                 termination=e['failure_reason'],targets_available=len(item.target_object_ids))
    (private/'opportunities.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
