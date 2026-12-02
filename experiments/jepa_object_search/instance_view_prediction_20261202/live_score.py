"""Official isolated replay, at the same checkpoint, on the branch's recorded actions."""
from pathlib import Path
import sys
import json
import cv2
import numpy as np
from live_forecasts import ForecastAudit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_cue_schedule_20261202'))
import live_audit

if __name__=='__main__':
    live_audit.HERE=HERE
    arm=sys.argv[1] if len(sys.argv)>1 else 'instance_view'
    assert arm in ('instance_view','instance_handoff','instance_mask_handoff')
    receipt,=(HERE/'trials'/arm).glob('*/accepted.json')
    verified=json.loads(receipt.read_bytes())
    private=ROOT/'mapping_runtime/runs'/verified['run_id']/'agent/persistent_revisit.jsonl'
    events=[v for v in live_audit.rows(private) if 228<=v['step']<256]
    forecasts=[v for v in events if v['event']=='instance_forecast_issued']
    mapper=json.loads((receipt.parent/'mapper/mapper_process.json').read_bytes())['run']
    keyframes=ROOT/'mapping_runtime/runs'/mapper/'mapping/keyframes'
    sources={int(r['source_step'])+1:int(r['frame']) for r in events if r['event']=='cue_review_started'}
    images={}
    for t,frame in sources.items():
        path=keyframes/f'frame_{frame:06d}.png'
        if path.is_file():
            images[t]=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    with np.load(receipt.parent/'trial_masks_private.npz') as archive:
        masks={k:archive[k] for k in archive.files}
    actions=json.loads(receipt.with_name('executed_actions_private.json').read_bytes())
    create_env=live_audit.environment
    stream={}
    def with_observer(*args,**kwargs):
        env,ds,item=create_env(*args,**kwargs)
        stream['env']=env
        stream['scorer']=ForecastAudit(forecasts,item.target_object_ids,actions,228,28,events,images,masks)
        return env,ds,item
    class Observer(live_audit.RecordedActions):
        def act(self,obs):
            stream['scorer'].observe(stream['env'],obs.step_count)
            return super().act(obs)
    live_audit.environment=with_observer
    live_audit.RecordedActions=Observer
    evaluate=live_audit.evaluate
    def score(*args,**kwargs):
        result=evaluate(*args,**kwargs)
        ep,=result['episodes']
        targets=stream['scorer'].targets
        reports=[dict(action=r['step']+1,new_ordinals=[targets.index(int(v))+1 for v in r['new_targets']],
                      outside=not bool(r['near_targets']),false=bool(r['is_false_positive']),
                      over_quota=bool(r.get('over_quota_targets'))) for r in ep['report_events'] if r['step']>=228]
        live_audit.put(HERE/f'live_{arm}_official_reports.json',reports)
        return result
    live_audit.evaluate=score
    live_audit.audit(arm)
    verified=stream['scorer'].final()
    live_audit.put(HERE/f'live_{arm}_forecast_result.json',verified)
    live_audit.put(HERE/f'live_{arm}_reference_tracking.json',stream['scorer'].physical_tracking(verified))
