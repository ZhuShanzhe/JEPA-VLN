"""Reconstruct pre-action RGB and cache frozen detector outputs for the paired trigger test."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIOR = ROOT/'door_mask_candidates_20261202'
PRIVATE = HERE/'paired_private'
START, END = 214, 245  # inclusive, using the original one-based action numbering


def lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def recording():
    actions_file, = (PRIOR/'trials/full').glob('*/executed_actions_private.json')
    actions = json.loads(actions_file.read_bytes())
    trace, = [p for p in (ROOT/'mapping_runtime/runs').glob('breakpoint_*/agent/action_trace.jsonl')
              if abs(p.stat().st_mtime-actions_file.stat().st_mtime)<1200
              and [r['actual_action']['id'] for r in lines(p)]==actions]
    return actions, trace


def generate():
    from habitat.sims.habitat_simulator.actions import HabitatSimActions
    sys.path.insert(0, str(ROOT/'door_positive_report_20261202'))
    from replay_positive import case,evidence,environment,_reset_environment,_env_action
    actions, trace = recording()
    _, archive, episode = evidence('fixed_jepa',case(32))
    env,ds,item = environment(archive,episode)
    PRIVATE.mkdir(exist_ok=True)
    truth = {}
    try:
        _reset_environment(env,item,ds)
        agent = env.sim.get_agent(0)
        for idx,action in enumerate(actions[:END]):
            n = idx+1
            if n>=START:
                packet=env.sim.get_sensor_observations()
                rgb=np.asarray(packet['rgb'])[...,:3]
                semantic=np.squeeze(packet['semantic'])
                truth[n]={}
                for ordinal in (3,5):
                    y,x=np.where(semantic==int(item.target_object_ids[ordinal-1]))
                    if len(x)>=103:
                        h,w=semantic.shape
                        target=np.array([x.min(),y.min(),x.max()+1,y.max()+1])*[518/w,518/h,518/w,518/h]
                        truth[n][ordinal]=target.tolist()
                frozen=PRIOR/'private_opportunity_frames'/f'{n}_rgb.png'
                if frozen.is_file():
                    from_file=cv2.cvtColor(cv2.imread(str(frozen)),cv2.COLOR_BGR2RGB)
                    assert np.array_equal(rgb,from_file), n
                assert cv2.imwrite(str(PRIVATE/f'{n}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
            else:
                assert action in (0,6)
    finally:
        env.close()
    frames={r['step']+1:dict(frame_id=r['mapping_frame_id'],is_keyframe=r['mapping']['is_keyframe'],
                              previous_action=actions[r['step']-1]) for r in lines(trace) if START<=r['step']+1<=END}
    (PRIVATE/'feeds.json').write_text(json.dumps(frames))
    (PRIVATE/'truth_for_scoring.json').write_text(json.dumps(truth))
    print('RGB replay',len(frames),'frames. Five original opportunity RGBs verified byte-for-byte.')


def detect():
    sys.path.insert(0,str(ROOT/'jepa_reid_v21/detector'))
    from proposal_worker import ProposalWorker
    det=ProposalWorker(ROOT/'b_verification/env/bin/python',ROOT,'cuda','base')
    try:
        outputs={}
        for n in range(START, END+1):
            image=cv2.cvtColor(cv2.imread(str(PRIVATE/f'{n}.png')),cv2.COLOR_BGR2RGB)
            image=cv2.resize(image,(518,518),interpolation=cv2.INTER_AREA)
            outputs[n]=det.detect(np.ascontiguousarray(image),'door')
    finally:
        det.close()
    (PRIVATE/'detections.json').write_text(json.dumps(outputs))
    print('Frozen detector outputs',len(outputs))


if __name__=='__main__':
    os.umask(0o077)
    {'rgb':generate,'detect':detect}[sys.argv[1]]()
