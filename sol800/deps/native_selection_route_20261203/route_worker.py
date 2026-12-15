"""Score safe movements with the frozen JEPA verification utility using map-space geometry."""
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'persistent_revisit_20261201'))
from view_worker import frozen,pose_candidates,shortest_options,supported_footprints,OccupancyPatch,encode_current,path,visual_input
from layout_paths import axes,layout_features
from low_memory import LowMap,SWEEP


def route_features(plan,patch,anchor,training_mean):
    """Original 32 route inputs with three image-position/size fields held at their training means."""
    points=path(plan)
    end=points[-1] if len(points) else np.zeros(2)
    yaw=(plan.count(2)-plan.count(3))*math.pi/6
    toward=anchor[[0,2]]-end
    forward=toward@axes(yaw)[1]
    ang=math.atan2(-toward[0],toward[1])-yaw
    distance=np.linalg.norm(toward)
    geometry=np.r_[end,training_mean[2:4],forward,math.sin(yaw),math.cos(yaw),training_mean[7]]
    if len(points):
        layout=layout_features(patch,plan,np.zeros(2),0.,anchor[[0,2]])
    else:
        ray=np.arange(1,10)[:,None]/10*anchor[[0,2]]
        cells=patch.query(ray[:,0],ray[:,1])
        layout=np.r_[0,0,0,np.mean(cells==0),np.mean(cells==2),distance,len(plan)/30,0]
    joint=np.r_[math.sin(ang),math.cos(ang),min(distance/5,3),
                (np.linalg.norm(anchor[[0,2]])-distance)/5,end/3,plan.count(1)==0,
                (len(plan)-plan.count(1))/12]
    def cone(p,heading):
        a=heading+np.radians([-36,-18,0,18,36])
        rays=np.stack([-np.sin(a),np.cos(a)],axis=-1)
        xy=p+rays[:,None,:]*np.array([.35,.8,1.35,2.,3.])[None,:,None]
        return patch.query(xy[:,:,0],xy[:,:,1])
    a,b=cone(np.zeros(2),0),cone(end,yaw)
    unseen=lambda v:np.mean((v==0)&(np.cumsum(v==2,axis=1)==0))
    length=.25*len(points)
    extension=np.r_[1,min((length-np.linalg.norm(end))/2,2),np.mean(b==2),unseen(b),
                    unseen(b)-unseen(a),np.mean(b[0]!=b[-1]),np.mean(b[:,0]==2),min(length/4,2)]
    return np.r_[np.clip(geometry,-15,15),layout,joint,extension].astype(np.float32)


def query(worker,data,meta):
    anchor=data['anchors'][0]
    cells=data['cells']
    patch=OccupancyPatch(0.,0.,'verification',0,meta['step'])
    patch.cells[:]=cells
    low=LowMap()
    low.observe(data['depth'],(0.,0.,0.),step=meta['step'])
    free=bool(np.all(patch.query(SWEEP[:,0],SWEEP[:,1])==1) and low.sweep(0.,0.,0.)['state']!='blocked')
    resume=meta.get('resume')
    if resume is not None:
        safe=bool(resume and len(resume)<=meta['remaining'] and supported_footprints([resume],cells)[0]
                  and (resume[0]!=1 or free))
        return dict(actions=resume if safe else [],reason='resumed' if safe else 'clearance_changed')
    plans=pose_candidates(anchor,meta['remaining'])
    if not plans:return dict(actions=[],reason='no_candidates')
    allowed=supported_footprints(plans,cells)&np.array([p[0]!=1 or free for p in plans])
    plans=[p for p,k in zip(plans,shortest_options(plans,allowed)) if k]
    if not plans:return dict(actions=[],reason='no_safe_pose')
    images=[visual_input(data['rgb']),visual_input(data['crop_0'])]
    context=encode_current(worker.encoder.encode(images).ravel(),anchor,data['boxes'][0])
    means=np.asarray(worker.ranker.mu).reshape(-1)[-32:]
    features=np.stack([route_features(p,patch,anchor,means) for p in plans])
    score=np.asarray(worker.ranker.score(context,features)['utility'],float).reshape(-1)
    if len(score)!=len(plans) or not np.isfinite(score).all():
        raise RuntimeError('invalid frozen route head reply')
    return dict(actions=plans[int(np.argmax(score))],reason='frozen_route_utility',candidates=len(plans))


if __name__=='__main__':
    worker=frozen.Worker()
    print('LIVE_READY',flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        with np.load(request['path']) as data:reply=query(worker,data,request['meta'])
        print('LIVE_RESULT '+json.dumps(reply),flush=True)
