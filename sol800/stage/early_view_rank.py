"""Rank in-place camera actions using projective rays and the frozen JEPA view head."""
import json
import math
from pathlib import Path
import sys

import numpy as np

STAGE=Path(__file__).resolve().parent
sys.path.insert(0,str(STAGE.parent/"instance_view_prediction_20261202"))
from instance_view_worker import Worker, framing

TURNS={2:(1,0),3:(-1,0),4:(0,1),5:(0,-1)}


def rotation(rays,yaw,pitch):
    c,s=math.cos(yaw),math.sin(yaw)
    x,y,z=rays.T
    x,z=c*x+s*z,-s*x+c*z
    cp,sp=math.cos(pitch),math.sin(pitch)
    return np.c_[x,cp*y-sp*z,sp*y+cp*z]


def choose(packet,worker):
    box=packet["box"]
    focal=float(packet["focal"])
    base_pitch=math.radians(float(packet["source_pitch"]))
    corners=np.r_[np.array([[box[0],box[1]],[box[0],box[3]],
                             [box[2],box[1]],[box[2],box[3]]]), [(.5*(box[:2]+box[2:]))]]
    source=np.c_[(corners[:,0]-.5)/focal,(.5-corners[:,1])/focal,np.ones(5)]
    rays=rotation(source,0.,-base_pitch)
    direction=np.array([0,0])
    seen={tuple(direction)}
    for move in packet["turns"]:
        direction+=TURNS[int(move)]
        seen.add(tuple(direction))
    options=[]
    for move,delta in TURNS.items():
        y,p=direction+delta
        if (y,p) in seen or abs(y)>2 or abs(p)>2:
            continue
        yaw,pitch=math.radians(30*y),base_pitch+math.radians(30*p)
        if abs(pitch)>math.radians(60):
            continue
        projected=rotation(rays,yaw,pitch)
        if np.any(projected[:,2]<=.05):
            continue
        uv=.5+projected[:,:2]/projected[:,2,None]*[focal,-focal]
        if not np.all((uv[-1]>=.05)&(uv[-1]<=.95)):
            continue
        geom=np.r_[uv[:4].min(0),uv[:4].max(0)]
        options.append(dict(action=move,pixel=uv[-1].tolist(),geom=geom,ray=projected[-1],yaw=-yaw))
    if not options:
        return dict(action=None,options=[])
    result=worker.predictor.predict_batch(worker.feature(packet["crop"]),box,source[-1],
                   np.array([o["ray"] for o in options]),np.array([o["yaw"] for o in options]),
                   np.array([focal,focal]))
    dim=framing(np.array([o["geom"] for o in options]))
    pred=framing(np.asarray(result["boxes"]))
    scores=.65*np.where(result["valid"] & np.isfinite(pred),pred,0.)+.35*dim
    winning=options[int(np.argmax(scores))]
    return dict(action=winning["action"],pixel=winning["pixel"],
                options=[dict(action=o["action"],score=float(v)) for o,v in zip(options,scores)])


if __name__=="__main__":
    with np.load(sys.argv[1],allow_pickle=False) as packet:
        result=choose(packet,Worker())
    print("INPLACE "+json.dumps(result,allow_nan=False),flush=True)
