"""Fixed-camera diagnostic on the first depth-supported proposal of the prior continuation."""
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = HERE/'camera_private'


def capture(final=False):
    import cv2
    import quaternion
    from habitat.sims.habitat_simulator.actions import HabitatSimActions
    sys.path.insert(0,str(ROOT/'door_positive_report_20261202'))
    from replay_positive import case,evidence,environment,_reset_environment,_env_action
    parent = ROOT/'door_cue_schedule_20261202'
    runs = HERE/'trials/instance_mask_handoff' if final else parent/'trials/new'
    receipt, = runs.glob('*/accepted.json')
    actions = json.loads(receipt.with_name('executed_actions_private.json').read_bytes())
    episode_log = ROOT/'mapping_runtime/runs'/json.loads(receipt.read_bytes())['run_id']/'agent'
    log = [r for r in map(json.loads,(episode_log/'persistent_revisit.jsonl').read_bytes().splitlines()) if r.get('step',0)>=228]
    source_mask = None
    if final:
        first, = [r for r in log if r['event']=='instance_reference_anchored']
        start = first['source_action']
        region = np.asarray(first['region'])
        key = '_'.join(map(str,[start,*np.rint(region).astype(int)]))
        with np.load(receipt.parent/'trial_masks_private.npz') as recovered:
            source_mask = recovered[key]
        norm_box = region/518
    else:
        first = next(r for r in log if r['event']=='door_mask_depth')
        start = first['source_step']+1
        norm_box = np.asarray(first['regions'][0])/518
    _,inputs,ep = evidence('fixed_jepa',case(32))
    env,ds,item = environment(inputs,ep)
    capture_rows = []
    truth = []
    try:
        _reset_environment(env,item,ds)
        agent = env.sim.get_agent(0)
        camera = next(s for s in agent.agent_config.sensor_specifications if s.uuid=='rgb')
        angle = float(camera.hfov)
        for n,action in enumerate(actions+([0] if final else []),1):
            if n>=start:
                sensors = env.sim.get_sensor_observations()
                rgb = np.asarray(sensors['rgb'])[...,:3]
                h,w = rgb.shape[:2]
                focal = np.array([.5,.5*w/h])/math.tan(math.radians(angle)/2)
                opt = agent.get_state().sensor_states['rgb']
                basis = quaternion.as_rotation_matrix(opt.rotation)@np.diag([1.,1.,-1.])
                forward = basis[:,2]
                heading = math.atan2(forward[2],forward[0])
                if n==start:
                    l,t,r,b = np.round(norm_box*[w,h,w,h]).astype(int)
                    xs,ys = np.meshgrid(np.arange(l,r),np.arange(t,b))
                    z = np.squeeze(sensors['depth'])[t:b,l:r]
                    mask = np.isfinite(z)&(z>.05)
                    if source_mask is not None:
                        mask &= cv2.resize(source_mask.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST)[t:b,l:r]>0
                    assert np.any(mask)
                    xyz = np.stack([((xs+.5)/w-.5)*z/focal[0],(.5-(ys+.5)/h)*z/focal[1],z],axis=-1)
                    measured = np.median(xyz[mask],axis=0)
                    world = basis@measured+opt.position
                    yaw0 = heading
                    source_rgb = rgb.copy()
                rel = basis.T@(world-opt.position)
                capture_rows.append([*rel,math.remainder(heading-yaw0,math.tau)])
                # Semantics is retained separately as an evaluation label only.
                sem = np.squeeze(sensors['semantic'])
                if n==start:
                    labels,counts = np.unique(sem[t:b,l:r][mask] if final else sem[t:b,l:r],return_counts=True)
                    identity = int(labels[counts.argmax()])
                    assert identity in set(map(int,item.target_object_ids))
                yy,xx = np.where(sem==identity)
                visible = len(xx)>=103
                box = np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])/[w,h,w,h] if visible else [0.]*4
                truth.append([visible,*box])
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
            else:
                assert action in (0,6)
    finally:
        env.close()
    PRIVATE.mkdir(exist_ok=True)
    name = 'final_' if final else ''
    np.savez(PRIVATE/(name+'source.npz'),rgb=source_rgb,box=norm_box,poses=capture_rows,f=focal,start=start)
    np.save(PRIVATE/(name+'labels.npy'),truth)


def evaluate(final=False):
    from instance_view_worker import Worker,input_crop
    name = 'final_' if final else ''
    with np.load(PRIVATE/(name+'source.npz')) as data:
        poses = data['poses']
        worker = Worker()
        feature = worker.feature(input_crop(dict(source_rgb=data['rgb']),0,data['box']))
        result = worker.predictor.predict_batch(feature,data['box'],poses[0,:3],poses[1:,:3],poses[1:,3],data['f'])
        start = int(data['start'])
    labels = np.load(PRIVATE/(name+'labels.npy'))[1:]
    if final:
        replay=json.loads((HERE/'live_instance_mask_handoff_forecast_result.json').read_bytes())
        spans=[f for f in replay['forecasts'] if f['next']['status'] in ('scored','target_not_visible')]
        assert all(f['reference_action']==start for f in spans)
        ix=[f['issued_action']-start for f in spans]
        assert labels[ix,0].astype(bool).tolist()==[f['next']['status']=='scored' for f in spans]
        labels=labels[ix]
        for k in ('boxes','projection_boxes'):
            result[k]=result[k][ix]
    truth = labels[:,1:]
    vis = labels[:,0].astype(bool)
    out = dict(source_action=start,visible_transitions=int(vis.sum()),other_transitions=int((~vis).sum()),
               inputs='depth median within the original SAM mask, known replay camera transform and source crop' if final else 'depth median within first accepted box, known replay camera transform and source crop')
    for key in ('boxes','projection_boxes'):
        box = result[key]
        area = np.maximum(0,box[:,2:]-box[:,:2]).prod(1)
        gt_area = (truth[:,2:]-truth[:,:2]).prod(1)
        common = (np.minimum(box[:,2:],truth[:,2:])-np.maximum(box[:,:2],truth[:,:2])).clip(min=0).prod(1)
        iou = common/np.maximum(1e-8,area+gt_area-common)
        out[key] = dict(mean_iou_on_visible=round(float(iou[vis].mean()),4),
                        median_iou_on_visible=round(float(np.median(iou[vis])),4),
                        iou_at_half_on_visible=int(np.sum((iou>=.5)&vis)),
                        nonempty_on_invisible=int(np.sum((area>0)&(~vis))))
    (HERE/(name+'camera_results.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':
    os.umask(0o077)
    {'capture':capture,'evaluate':evaluate}[sys.argv[1]](sys.argv[2:]==['final'])
