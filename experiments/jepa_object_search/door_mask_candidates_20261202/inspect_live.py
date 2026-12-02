"""Audit target content of mask boxes reaching the metric matching input."""
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_positive_report_20261202'))
from replay_positive import replay,case,evidence,environment,_reset_environment,_env_action,HabitatSimActions
from summary_closed import run_data


def inspect(panel):
    branch,logs=run_data(panel)
    _,path,ep=evidence('fixed_jepa',case(32))
    env,ds,item=environment(path,ep)
    boxes={}
    for row in logs:
        if row['event']=='door_mask_depth':
            boxes.setdefault(row['source_step'],set()).update(tuple(b) for b in row['regions'])
    frames={}
    try:
        _reset_environment(env,item,ds)
        for t,row in enumerate(ep['paper']['steps'][:branch['cut']]+branch['events']):
            if t in boxes:
                sem=np.squeeze(env.sim.get_sensor_observations()['semantic'])
                h,w=sem.shape
                stats=[]
                for box in sorted(boxes[t]):
                    l,u,r,b=np.rint(np.asarray(box)*[w,h,w,h]/518).astype(int)
                    crop=sem[u:b,l:r]
                    if crop.size:
                        purity=float(np.isin(crop,item.target_object_ids).mean())
                        stats.append(round(purity,4))
                frames[str(t+1)]=stats
            a=row['action']
            if a in (1,2,3):
                env.sim.get_agent(0).act(getattr(HabitatSimActions,_env_action(a)))
            elif a in (4,5):
                env.task.actions[_env_action(a)].step(task=env.task)
    finally:
        env.close()
    return dict(source_frames=len(frames),majority_target_frames=sum(max(s,default=0)>.5 for s in frames.values()),
                box_target_fractions=frames)


if __name__=='__main__':
    results={tag:inspect(panel) for tag,panel in [
        ('previous',ROOT/'door_confidence_20261202/trials/confidence_tiers'),('corrected',HERE/'trials/mask_candidates')]}
    (HERE/'live_matching_input.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results))
