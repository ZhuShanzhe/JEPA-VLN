"""Score safe candidate poses and forecast the instance box after the next and last actions."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'door_disambiguation_20261202'), str(ROOT/'jepa_reid_v20/model')]
from pair_view_worker import (LowMap, OccupancyPatch, SWEEP, describe_candidate, encode_current, frozen,
                              pair_view_score, path, pose_candidates, shortest_options, supported_footprints,
                              visual_input)
from reid_model import Encoder, preprocess
from prediction import ViewLocationPredictor


def camera_after(anchor, plan, pitch):
    """Current gravity-level coordinates about the native optical centre to future optical coordinates."""
    points = path(plan)
    x,z = points[-1] if len(points) else (0.,0.)
    yaw = (plan.count(2)-plan.count(3))*math.pi/6
    c,s = math.cos(yaw),math.sin(yaw)
    right,up,forward = anchor
    right,forward = c*(right-x)+s*(forward-z), -s*(right-x)+c*(forward-z)
    cp,sp = math.cos(pitch),math.sin(pitch)
    return [right,cp*up-sp*forward,sp*up+cp*forward], yaw


def source_box(box):
    center = box[:2]
    half = box[2:4]/2
    return np.clip(np.r_[center-half, center+half],0,1)


def input_crop(p, i, box):
    if 'source_rgb' not in p:
        return p[f'crop_{i}']
    rgb = p['source_rgb']
    size = np.array(rgb.shape[1::-1])
    pad = .15*(box[2:]-box[:2])
    l,t = np.floor(np.clip(box[:2]-pad,0,1)*size).astype(int)
    r,b = np.ceil(np.clip(box[2:]+pad,0,1)*size).astype(int)
    return rgb[t:b,l:r]


def framing(boxes):
    clipped = np.clip(boxes,0,1)
    size = np.maximum(0,clipped[:,2:]-clipped[:,:2])
    center = (clipped[:,:2]+clipped[:,2:])*.5
    near_edge = np.min(np.c_[clipped[:,:2],1-clipped[:,2:]],axis=1)
    # Pixel support increases with area; favour centered, untruncated observations.
    edges = .5+.5*np.clip(near_edge/.05,0,1)
    return np.sqrt(size.prod(axis=1))*(1-np.max(np.abs(center-.5),axis=1))*edges


class Worker:
    def __init__(self):
        self.base = frozen.Worker()
        self.appearance = Encoder(ROOT).base.eval()
        self.predictor = ViewLocationPredictor(HERE/'view_location.pt')
        self.cache = {}

    @torch.inference_mode()
    def feature(self,crop):
        key = (crop.shape,hashlib.sha256(crop.tobytes()).digest())
        if key not in self.cache:
            value = self.appearance.forward_features(preprocess(crop)[None])['x_norm_clstoken']
            if len(self.cache)>=32:
                del self.cache[next(iter(self.cache))]
            self.cache[key] = F.normalize(value.float(),dim=-1)[0].cpu().numpy()
        return self.cache[key]

    def forecast(self,p,m,index,plans):
        if any(k not in p for k in ('native_anchors','source_anchors','source_yaws','focal_xy')):
            return None
        box = source_box(p['boxes'][index])
        source = p['source_anchors'][index]
        anchor = p['native_anchors'][index]
        source_yaw = float(np.asarray(p['source_yaws']).reshape(-1)[index])
        pitch = float(np.asarray(p.get('camera_pitch',0.)).ravel()[0])
        focal = np.asarray(p['focal_xy']).reshape(2)
        if not np.isfinite(np.r_[source,anchor,source_yaw,box,pitch,focal]).all() or source[2]<=.05 or np.any(focal<=0):
            return None
        crop = input_crop(p,index,box)
        if not crop.size:
            return None
        calibrated_box = box
        if 'source_focal_xy' in p:
            source_focal = np.asarray(p['source_focal_xy']).reshape(2)
            if np.isfinite(source_focal).all() and np.all(source_focal>0):
                # The head assumes shared intrinsics. Re-express only its source box in
                # target focal units; the visual features still come from the original pixels.
                calibrated_box = .5+(box-.5)*np.tile(focal/source_focal,2)
        poses = [camera_after(anchor,plan,pitch) for plan in plans]
        rays = np.asarray([v[0] for v in poses])
        yaw = np.asarray([math.remainder(source_yaw-m['map_yaw']-v[1],math.tau) for v in poses])
        output = self.predictor.predict_batch(self.feature(crop),calibrated_box,source,rays,yaw,focal)
        boxes = np.asarray(output['boxes'],float)
        valid = np.asarray(output['valid'],bool) & (rays[:,2]>.05)
        if boxes.shape!=(len(plans),4) or valid.shape!=(len(plans),):
            raise ValueError('invalid position output shape')
        valid &= np.isfinite(boxes).all(axis=1) & (boxes[:,2:]>boxes[:,:2]).all(axis=1)
        # A box clipped by the model to the image boundary cannot prove that a target behind the camera is visible.
        quality = np.zeros(len(plans))
        quality[valid] = framing(boxes[valid])
        return boxes,valid,quality

    def query(self,p,m):
        patch = OccupancyPatch(0.,0.,'instance',0,0)
        patch.cells[:] = p['cells']
        low = LowMap()
        low.observe(p['depth'],(0.,0.,0.),step=int(m['step']))
        forward_ok = np.all(patch.query(SWEEP[:,0],SWEEP[:,1])==1) and low.sweep(0.,0.,0.)['state']!='blocked'
        resume = tuple(m.get('resume') or ())
        if resume:
            plans = [resume] if len(resume)<=m['remaining'] else []
        else:
            proposals = {plan for anchor in p['anchors'] for plan in pose_candidates(anchor,m['remaining'])}
            if m['remaining']>=1:
                proposals.add((1,))
            plans = sorted(proposals,key=lambda v:(len(v),v))
        if plans:
            allowed = supported_footprints(plans,p['cells']) & np.array([plan[0]!=1 or forward_ok for plan in plans])
            plans = [plan for plan,ok in zip(plans,shortest_options(plans,allowed)) if ok]
        if not plans:
            return dict(actions=[],forecast=[],reason='no_safe_candidate')

        # Forecast the current frame, the view after a single applied action, and the scheduled endpoint.
        unique = list(dict.fromkeys([(),*plans,*(plan[:1] for plan in plans)]))
        ix = {plan:j for j,plan in enumerate(unique)}
        indices = [ix[plan] for plan in plans]
        estimates = [self.forecast(p,m,i,unique) for i in range(len(p['anchors']))]
        j = 0
        if not resume:
            utilities = []
            gains = []
            for i,(anchor,box,estimate) in enumerate(zip(p['anchors'],p['boxes'],estimates)):
                images = [visual_input(p['rgb']),visual_input(p[f'crop_{i}'])]
                context = encode_current(self.base.encoder.encode(images).ravel(),anchor,box)
                candidates = np.stack([describe_candidate(plan,patch,np.zeros(2),0.,anchor,box) for plan in plans])
                utilities.append(self.base.ranker.score(context,candidates)['utility'])
                if estimate is not None:
                    _,valid,quality = estimate
                    # Prefer measurable improvement relative to the same anchor's current view.
                    gain = np.log((.05+quality[indices])/(.05+quality[ix[()]]))
                    gains.append(np.where(valid[indices],np.clip(gain,-1,1),-1.))
            scores = np.array(pair_view_score(plans,p['anchors'],np.asarray(utilities).T))
            if gains:
                scores += np.min(gains,axis=0)
            if not np.isfinite(scores).all():
                raise ValueError('nonfinite view score')
            j = int(np.argmax(scores))
        plan = plans[j]
        a,b = ix[plan],ix[plan[:1]]
        forecast = []
        for estimate in estimates:
            if estimate is None:
                forecast.append(dict(box=None,next_box=None,visible=False,next_visible=False,mode='missing_geometry'))
                continue
            boxes,valid,_ = estimate
            forecast.append(dict(box=boxes[a].tolist() if valid[a] else None,
                                 next_box=boxes[b].tolist() if valid[b] else None,
                                 visible=bool(valid[a]),next_visible=bool(valid[b]),mode='jepa_location'))
        return dict(actions=list(plan),reason='resumed_clearance' if resume else 'instance_view_forecast',
                    candidates=len(plans),anchors=len(estimates),forecast=forecast)


if __name__=='__main__':
    worker = Worker()
    print('LIVE_READY',flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with np.load(request['path'],allow_pickle=False) as values:
                reply = worker.query(values,request['meta'])
        except (KeyError,ValueError,RuntimeError) as exc:
            reply = dict(error=str(exc)[:250],actions=[],forecast=[])
        print('LIVE_RESULT '+json.dumps(reply,allow_nan=False),flush=True)
