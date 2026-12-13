"""Render real paired position/yaw/pitch endpoints in HSSD."""
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import os
import sys

import cv2
import habitat_sim as hs
from habitat_sim.agent import ActionSpec, ActuationSpec
import magnum as mn
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'pose_horizon_20261128'))
from pose_data import ASSETS, SOURCE_H, camera, inventory

SIZE=192
FOCAL=.5/math.tan(math.radians(60))
ANGLE=math.pi/6
RUNTIME_ACTIONS={1:'move_forward',2:'turn_left',3:'turn_right',4:'look_up',5:'look_down'}
ORIGIN_PITCH=-15.
STEMS=((),(1,),(1,1,1),(2,1,1),(3,1,1),(2,2,1,1),(3,3,1,1),(2,2,2,1),(3,3,3,1))
PITCHES=(-45.,-15.,15.,45.)


def simulator(house):
    asset_root=ASSETS
    if house=='108736611_177263226':
        compat=json.loads((ASSETS.parent.parent/'manifests/material_compatibility.json').read_text())
        assert house in compat['referencing_scenes']
        asset_root=Path(compat['overlay'])
    settings=hs.SimulatorConfiguration()
    settings.scene_dataset_config_file=str(asset_root/'hssd-hab.scene_dataset_config.json')
    settings.scene_id=house
    settings.enable_physics=True
    settings.allow_sliding=False
    agent=hs.agent.AgentConfiguration(height=1.41,radius=.17)
    for name,kind in (('rgb',hs.SensorType.COLOR),('ids',hs.SensorType.SEMANTIC),('depth',hs.SensorType.DEPTH)):
        spec=hs.CameraSensorSpec()
        spec.uuid,spec.sensor_type,spec.resolution=name,kind,[SIZE,SIZE]
        spec.position,spec.hfov=mn.Vector3(0,SOURCE_H,0),mn.Deg(120)
        agent.sensor_specifications.append(spec)
    for number,name in RUNTIME_ACTIONS.items():
        agent.action_space[name]=ActionSpec(name,ActuationSpec(amount=.25 if number==1 else 30.))
    sim=hs.Simulator(hs.Configuration(settings,[agent]))
    nav=hs.NavMeshSettings()
    nav.set_defaults()
    nav.agent_height,nav.agent_radius,nav.include_static_objects=1.41,.17,True
    if not sim.recompute_navmesh(sim.pathfinder,nav):
        sim.close()
        raise RuntimeError(f'no navmesh for {house}')
    return sim


def basis(yaw,pitch):
    c,s=math.cos(yaw),math.sin(yaw)
    cp,sp=math.cos(pitch),math.sin(pitch)
    return np.array([[c,0,-s],[s*sp,cp,c*sp],[-s*cp,sp,-c*cp]])


def xyz(camera_base):
    return np.asarray(camera_base)+[0.,SOURCE_H,0.]


def depth_clearance(source_depth,source_basis,from_cam,endpoint_cam,anchor):
    # Use observed depth only, as the online planner does. Points outside
    # the source view contribute unknown support.
    rays=np.linspace(endpoint_cam,anchor,19)[1:-3]
    xyz_local=(rays-from_cam) @ source_basis.T
    depth=xyz_local[:,2]
    x=np.rint(SIZE*(.5+FOCAL*xyz_local[:,0]/np.maximum(depth,.05))).astype(int)
    y=np.rint(SIZE*(.5-FOCAL*xyz_local[:,1]/np.maximum(depth,.05))).astype(int)
    inside=(depth>.05)&(x>=0)&(y>=0)&(x<SIZE)&(y<SIZE)
    predicted=np.zeros(len(x))
    predicted[inside]=source_depth[y[inside],x[inside]]
    supported=inside & np.isfinite(predicted)&(predicted>.1)
    return float(supported.mean()),float((supported&(predicted+.12<depth)).mean())


def target(obs, oid):
    mask=obs['ids'].squeeze()==oid
    y,x=np.nonzero(mask)
    if len(x)<6:
        return np.zeros(4,np.float32),0.,None,mask
    box=np.array([x.min(),y.min(),x.max()+1,y.max()+1],np.float32)/SIZE
    center=(box[:2]+box[2:])/2
    edge=float(np.min(np.r_[box[:2],1-box[2:]]))
    quality=min(1.,math.sqrt(len(x)/SIZE**2)*4)*(1-max(abs(center-.5)))*(.60+.40*np.clip(edge/.045,0,1))
    l,t,r,b=np.rint(box*SIZE).astype(int)
    crop=cv2.resize(obs['rgb'][t:b,l:r,:3],(112,112),interpolation=cv2.INTER_AREA)
    return box,float(quality),crop,mask


def live_anchor(obs, mask):
    y,x=np.nonzero(mask)
    z=obs['depth'].squeeze()[y,x]
    valid=np.isfinite(z)&(z>.08)
    if valid.sum()<12:
        return None
    x,y,z=x[valid],y[valid],z[valid]
    points=np.stack([((x+.5)/SIZE-.5)*z/FOCAL,(.5-(y+.5)/SIZE)*z/FOCAL,z],axis=1)
    return np.median(points,axis=0)


def plans(sim, start, heading):
    agent=sim.get_agent(0)
    initial=agent.get_state()
    for stem in STEMS:
        agent.set_state(initial,reset_sensors=False,infer_sensor_states=False)
        for action in stem:
            p=agent.state.position.copy()
            collision=agent.act(RUNTIME_ACTIONS[action])
            if action==1 and (collision or np.linalg.norm(agent.state.position-p)<.22):
                break
        else:
            yaw_steps=stem.count(2)-stem.count(3)
            for final_yaw in (-2,-1,0,1,2):
                turns=final_yaw-yaw_steps
                for pitch in PITCHES:
                    cost=len(stem)+abs(turns)+round(abs(pitch-ORIGIN_PITCH)/30)
                    if 0<cost<=8:
                        yield agent.state.position.copy(),heading+ANGLE*final_yaw,pitch,cost
                        # camera() can replace orientation while rendering;
                        # all yaw/pitch alternatives reuse this actual endpoint.


def collect(split,house,limit):
    suffix='private_render_blind60' if split=='blind' else 'private_render'
    source=ROOT/'new_view_20261129'/suffix/f'{split}_{house}'
    dst=HERE/'samples_bound'/f'{split}_{house}.npz'
    if dst.is_file():
        return
    dst.parent.mkdir(mode=0o700,exist_ok=True)
    sim=simulator(house)
    inputs=[]; candidates=[]; future_crops=[]; start_crops=[]; grouped=[]
    try:
        all_instances=inventory(sim,ASSETS)
        allowed={sid for objects in all_instances.values() for sid,_,_ in objects}
        files=sorted(source.glob('*_sensor.npz'),key=lambda f:int(f.name.split('_')[0]))
        group_ids=set()
        for f in files:
            with np.load(f) as d:
                p,yaw,oid=d['position'],float(d['yaw']),int(d['oid'])
            if oid not in allowed:
                continue
            initial=camera(sim,p,yaw,SOURCE_H,ORIGIN_PITCH)
            box,quality,crop,mask=target(initial,oid)
            if crop is None or mask.sum()<24:
                continue
            pivot=live_anchor(initial,mask)
            if pivot is None:
                continue
            src_basis=basis(yaw,math.radians(ORIGIN_PITCH))
            anchor=xyz(p)+pivot@src_basis
            raw_depth=initial['depth'].squeeze().copy()
            index=len(start_crops)
            menu=[]
            seen=set()
            for dest,heading,pitch,cost in plans(sim,p,yaw):
                key=(*np.rint((dest-p)*100).astype(int),round((heading-yaw)/ANGLE),pitch)
                if key in seen:
                    continue
                seen.add(key)
                rad=math.radians(pitch)
                view=camera(sim,dest,heading,SOURCE_H,pitch)
                bbox,label,viewcrop,_=target(view,oid)
                new_basis=basis(heading,rad)
                ray=new_basis@(anchor-xyz(dest))
                relative=src_basis@(xyz(dest)-xyz(p))
                support,blocked=depth_clearance(raw_depth,src_basis,xyz(p),xyz(dest),anchor)
                aux=[*relative,math.sin(rad),math.cos(rad),math.sin(rad-math.radians(ORIGIN_PITCH)),
                     math.cos(rad-math.radians(ORIGIN_PITCH)),support,blocked]
                data=(index,box,pivot,ray,[math.remainder(yaw-heading,math.tau)],[FOCAL,FOCAL],aux,
                      bbox,label,cost,key[:3]==(0,0,0))
                menu.append((data,viewcrop))
            if not menu or max(x[0][8] for x in menu)<=quality+.015:
                # Keep both hard negatives and solvable groups; training must learn when to yield.
                if not menu or index%4!=0:
                    continue
            start_crops.append(crop)
            inputs.append(quality)
            grouped.append(oid)
            group_ids.add(oid)
            for row,im in menu:
                dst_idx=-1
                if im is not None:
                    dst_idx=len(future_crops)
                    future_crops.append(im)
                candidates.append((*row,dst_idx))
            if len(start_crops)>=limit:
                break
    finally:
        sim.close()
    if not candidates:
        raise RuntimeError(f'no samples for {house}')
    x=list(zip(*candidates))
    fields=('group','source_box','source_anchor','target_anchor','yaw','focal','aux','future_box','quality',
            'cost','inplace','target_index')
    temp=dst.with_suffix('.partial.npz')
    np.savez_compressed(temp,**dict(zip(fields,map(np.asarray,x))),source_crops=np.asarray(start_crops),
                        target_crops=np.asarray(future_crops),source_quality=np.asarray(inputs),instance=np.asarray(grouped))
    temp.replace(dst)
    print(split,house,'sources',len(inputs),'instances',len(group_ids),'endpoints',len(candidates),
          'in_place',int(np.sum(x[10])),'visible',len(future_crops),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',required=True,choices=['train','val','blind'])
    parser.add_argument('--worker',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--limit',type=int,default=10)
    args=parser.parse_args()
    splits=json.loads((ROOT/'new_view_20261129/view_design.json').read_text())['cohorts']
    assert len(set(sum((v for v in splits.values()),[])))==sum(map(len,splits.values()))
    for house in splits[args.split][args.worker::args.workers]:
        collect(args.split,house,args.limit)
