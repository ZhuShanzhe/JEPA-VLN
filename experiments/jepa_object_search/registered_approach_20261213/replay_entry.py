"""Registered-cue test on a frozen prefix. No online API, no simulated review result."""
from types import SimpleNamespace
import json
from pathlib import Path
import numpy as np
from replay_physical import (Controller, REF, TRIAL, LOG, STAGE, load, audit, case, environment, evidence,
    _env_action, _reset_environment, capture_bundle, vggt_rgb, MetricCameraMap, digest)

def run():
    routes=[json.loads(x)for x in LOG.read_text().splitlines() if x.endswith('}')]
    actions=load(TRIAL/'executed_actions_private.json')
    truth=load(REF/'supervision/matched_steps_private.json')
    _,man,b=evidence('native',case(14))
    cfg=load(Path(man))['manifest']['arguments']
    env,ds,ep=environment(man,b)
    pitch=-15
    controller=None
    mapper=MetricCameraMap()
    heading=0
    last=None
    cut=215
    task=3
    accepted={r['cid']:r['source_step']for r in routes if r['step']<=cut and
        r['event']=='cue_navigation_eligibility' and r.get('instance_id')==task and
        r.get('native_status') in ('active','resolved_duplicate')}
    rows={r['cid']:dict(r,source_step=accepted[r['cid']]) for r in routes if r['step']<=cut and
        r['event']=='native_proposal' and r['cid'] in accepted and r.get('pixel') and r.get('observed_bbox')}
    assert rows and all(r['source_step']<=cut for r in rows.values())
    print('confirmed before decision',accepted,'metric inputs',list(rows))
    trail=[]
    try:
        _reset_environment(env,ep,ds)
        for step in range(cut+15):
            raw=env.sim.get_sensor_observations()
            if step<=cut:
                assert truth[step]['rgb']==digest(raw['rgb'])
            pitch+=30*((last==4)-(last==5))
            heading=(heading+(last==2)-(last==3))%12
            if step>=180:
                obs=SimpleNamespace(episode_id='replay',max_steps=300,previous_action=last,
                    step_count=step,rgb=np.ascontiguousarray(raw['rgb'][...,:3]),depth=raw['depth'].squeeze()/10.)
                bundle=capture_bundle(obs,120.,10.,0.,1.5,vggt_rgb)
                assert bundle.measured_pose is None
                frame=mapper.add(bundle,last,pitch)
            if step<cut:
                act=actions[step]
            else:
                if not controller:
                    controller=Controller(mapper,rows,task,0,obs,heading)
                    controller._inbox={task:dict(at=step,wait=-1,attempts=0,
                        fresh=any(t==step for t in accepted.values()))}
                    controller._active_review=controller._approach=controller._adjust_owner=None
                    controller._active_frontier_key=controller.target_instance_id=None
                    controller.mode='explore'
                    controller._nav_recovery_queue=[]
                    controller._explore_recovery_queue=[]
                    controller._detour_prefix=[]
                    controller._instance_plan_failures={}
                    controller._unreachable_instance_ids=set()
                    controller._cue_ready_instances={task}
                    controller._pause_branch=lambda *args:None
                    controller._clear_current_target=lambda:None
                controller._obstacle_heading=heading
                act=controller.drive(obs,pitch)
                trail.append(dict(step=step,action=act,check=controller._foot(0),score=audit(env.sim,ep,cfg)))
                if act is None or act=='review':
                    break
            if act in (1,2,3,4,5):
                env.step(_env_action(act))
            last=act
        result=dict(cut=cut,matched_prefix_frames=cut+1,inputs=list(rows),actions=[v['action'] for v in trail],
                    first=trail[0]['score'],last=trail[-1]['score'],requests=0,reports=0)
        print(json.dumps(result),controller.logs[:2],controller.logs[-2:])
        file=STAGE/'entry_replay.json'
        file.write_text(json.dumps(dict(result,controller_events=controller.logs,steps=trail),indent=2))
    finally:
        env.close()

if __name__=='__main__':
    run()
