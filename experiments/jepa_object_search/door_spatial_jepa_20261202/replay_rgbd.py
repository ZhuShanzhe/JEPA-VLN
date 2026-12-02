"""Build the private, held-out HM3D RGB-D panel from recorded actions."""
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimDepthSensorConfig
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat_sim.utils.common import quat_rotate_vector
from omegaconf import OmegaConf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/part) for part in (
    'registered_instance_audit_20261201','door_disambiguation_20261202','door_second_view_20261202')]
from sources import case, evidence, environment, _env_action, _reset_environment, run_eval
from summary_door import run_data
from diagnose_identity import crop_box


def canonical(p):
    return np.asarray([p[0],-p[2],p[1]],np.float32)


def rgbd_environment(path,episode):
    original=run_eval.Env
    calibration={}
    def env(cfg):
        with read_write(cfg.habitat.simulator):
            sensors=cfg.habitat.simulator.agents.main_agent.sim_sensors
            rgb=sensors.rgb
            depth=OmegaConf.structured(HabitatSimDepthSensorConfig)
            for k in ('hfov','position','orientation'):
                depth[k]=rgb[k]
            calibration['focal']=259/math.tan(math.radians(float(rgb.hfov))/2)
            depth.height=depth.width=518
            depth.min_depth=.05
            depth.max_depth=12.
            depth.normalize_depth=False
            sensors['depth']=depth
        return original(cfg)
    with patch.object(run_eval,'Env',side_effect=env):
        env,ds,item=environment(path,episode)
    return env,ds,item,calibration['focal']


def depth_point(depth, box, state, focal):
    """Estimate a map point using only the provided box, depth, and pose."""
    l,t,r,b=np.asarray(box,int)
    stride=max(1,round(max(r-l,b-t)/45))
    margin=np.round(.13*np.array([r-l,b-t])).astype(int)
    u,v=np.meshgrid(np.arange(l+margin[0],r-margin[0],stride),np.arange(t+margin[1],b-margin[1],stride))
    d=depth[v,u]
    valid=np.isfinite(d)&(d>.08)&(d<11.8)
    d=d[valid]
    if len(d)<16:
        return np.full(3,np.nan),float('nan')
    median=np.median(d)
    keep=np.abs(d-median)<max(.24,.18*median)
    if keep.sum()<16 or keep.mean()<.55:
        return np.full(3,np.nan),float('nan')
    # Habitat depth is the Z coordinate in the optical frame.
    xyz=d[keep,None]*np.stack(((u[valid][keep]+.5-259)/focal,
                             -(v[valid][keep]+.5-259)/focal,
                             -np.ones(keep.sum())),axis=-1)
    eye=np.median(xyz,axis=0)
    world=state.position+quat_rotate_vector(state.rotation,eye)
    return canonical(world),float(np.std(d[keep]))


def main():
    old=ROOT/'door_second_view_20261202'
    original=np.load(old/'private_pair.npz')
    trial,logs=run_data(old/'trials/second_view')
    _,path,episode=evidence('fixed_jepa',case(32))
    env,ds,item,focal=rgbd_environment(path,episode)
    rows,images,geometries=[],[],[]
    try:
        _reset_environment(env,item,ds)
        agent=env.sim.get_agent(0)
        objects=env.sim.semantic_annotations().objects
        categories={objects[i].category.name().casefold() for i in item.target_object_ids}
        door_ids={i for i,o in enumerate(objects) if o and o.category and o.category.name().casefold() in categories}
        prepared={}
        for r in logs:
            if r['event']=='door_mask_depth' and 11<=r['source_step']<=38:
                prepared[r['source_step']]=r['regions']
        chosen_steps=set(range(11,39,2))|{29,30}|set(prepared)
        target=None
        for step,actionrow in enumerate(episode['paper']['steps'][:trial['cut']]+trial['events']):
            if step in chosen_steps:
                obs=env.sim.get_sensor_observations()
                rgb=np.asarray(Image.fromarray(obs['rgb'][...,:3]).resize((518,518),Image.Resampling.BICUBIC))
                sem=np.squeeze(obs['semantic'])
                depth=np.squeeze(obs['depth'])
                assert depth.shape==(518,518)
                state=agent.get_state().sensor_states['rgb']
                facing=canonical(quat_rotate_vector(state.rotation,np.asarray([0.,0.,-1.])))
                heading=float(math.atan2(facing[1],facing[0]))
                cam=canonical(state.position)
                ids,n=np.unique(sem[::4,::4],return_counts=True)
                available={int(i) for i,count in zip(ids,n) if i in door_ids and count>=60}
                box_set=[(box,'native',None) for box in prepared.get(step,[])]
                box_set += [(crop_box(sem,i),'complete',i) for i in sorted(available)]
                if step in (29,30):
                    mark='first' if step==29 else 'second'
                    jpg=original[mark]
                    bgr=cv2.imdecode(jpg,cv2.IMREAD_COLOR)
                    assert np.abs(bgr[...,::-1].astype(float)-rgb).mean()<=5
                    original_box=original['used'][step-29].astype(int)
                    l,t,r,b=np.round(original_box*len(sem)/518).astype(int)
                    crop=sem[t:b,l:r]
                    found=max(item.target_object_ids,key=lambda q:np.count_nonzero(crop==q))
                    if target is None:
                        target=found
                    assert found==target
                    box_set += [(original_box,mark+'_native',target),
                                (original['oracle'][step-29],mark+'_full',target)]
                else:
                    ok,jpg=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])
                    assert ok
                for box,tag,label in box_set:
                    l,t,r,b=np.asarray(box,int)
                    if min(r-l,b-t)<8 or (r-l)*(b-t)>.7*518**2:
                        continue
                    x0,y0,x1,y1=np.round(np.asarray(box)*len(sem)/518).astype(int)
                    crop=sem[y0:y1,x0:x1]
                    if label is None:
                        label=max(door_ids,key=lambda q:np.count_nonzero(crop==q))
                    purity=float(np.mean(crop==label))
                    # Semantic IDs label the panel only. Point estimation uses depth and the existing box.
                    if purity < .65 and not tag.startswith(('first_','second_')):
                        continue
                    point,spread=depth_point(depth,box,state,focal)
                    measure=np.r_[cam,heading,point,spread,np.asarray(box)/518]
                    rows.append(dict(step=step,tag=tag,identity=int(label),box=np.asarray(box).tolist(),purity=purity))
                    images.append(jpg)
                    geometries.append(measure)
            action=actionrow['action']
            if action in (1,2,3):
                agent.act(getattr(HabitatSimActions,_env_action(action)))
            elif action in (4,5):
                env.task.actions[_env_action(action)].step(task=env.task)
    finally:
        env.close()
    marked={row['tag'] for row in rows}
    assert {'first_native','first_full','second_native','second_full'} <= marked, sorted(marked)
    np.savez(HERE/'private_rgbd_panel.npz',meta=np.array(json.dumps(rows)),geometry=np.asarray(geometries,np.float32),
             **{f'rgb_{i}':b for i,b in enumerate(images)})
    print('panel',len(rows),'frames',len({r['step'] for r in rows}),
          'identities',len({r['identity'] for r in rows}),flush=True)


if __name__=='__main__':
    main()
