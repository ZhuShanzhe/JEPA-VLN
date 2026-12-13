"""Extend the frozen appearance-conditioned future head with full candidate poses."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'instance_view_prediction_20261202'),str(ROOT/'jepa_reid_v20/model')]
from prediction import JointHead, geometry
from reid_model import Encoder, preprocess


class PoseHead(JointHead):
    def __init__(self):
        super().__init__()
        self.pose=nn.Sequential(nn.Linear(9,64),nn.GELU(),nn.Linear(64,96))
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)
        self.evidence=nn.Sequential(nn.Linear(160,48),nn.GELU(),nn.Linear(48,2))

    def forward(self,z,box,src,dst,yaw,focal,aux):
        shape,center,extent,_=geometry(box,src,dst,yaw,focal)
        hidden=self.trunk(torch.cat([z*8,shape],1))+self.pose(aux)
        future=F.normalize(z+self.future(hidden)*.125,dim=-1)
        features=torch.cat([hidden,future*8],1)
        offset=self.location(features)
        center=center+offset[:,:2].tanh()*.16
        size=extent*torch.exp(offset[:,2:].tanh()*1.1)
        roi=torch.cat([center-size/2,center+size/2],1)
        visibility,quality=self.evidence(features).unbind(1)
        return roi,future,visibility,quality


def view_values(boxes):
    boxes=np.clip(boxes,0,1)
    size=np.maximum(boxes[:,2:]-boxes[:,:2],0)
    center=(boxes[:,:2]+boxes[:,2:])/2
    edge=np.min(np.c_[boxes[:,:2],1-boxes[:,2:]],axis=1)
    return np.sqrt(np.prod(size,axis=1))*(1-np.max(abs(center-.5),axis=1))*(.5+.5*np.clip(edge/.05,0,1))


def rank(scores,costs):
    return scores-.025*np.asarray(costs)


class PosePredictor:
    def __init__(self,device='cpu',weights=None):
        self.device=torch.device(device)
        self.encoder=Encoder(ROOT).base.to(self.device)
        self.net=PoseHead().to(self.device).eval()
        self.net.load_state_dict(torch.load(weights or HERE/'joint_pose.pt',map_location=self.device,
                                           weights_only=True)['state'])
        self.old=JointHead().to(self.device).eval()
        self.old.load_state_dict(torch.load(ROOT/'instance_view_prediction_20261202/view_location.pt',
                                            map_location=self.device,weights_only=True)['state'])

    @torch.inference_mode()
    def feature(self,crop):
        return self.encoder.forward_features(preprocess(crop)[None].to(self.device))['x_norm_clstoken']

    @torch.inference_mode()
    def evaluate(self,crop,box,source,views,yaw,focal,aux,feature=None):
        def tensor(x):
            return torch.as_tensor(x,device=self.device,dtype=torch.float32)
        if feature is None:
            feature=self.feature(crop)
        n=len(views)
        bs=tensor(box).reshape(1,4).expand(n,-1)
        src=tensor(source).reshape(1,3).expand(n,-1)
        dst,yd,fx,extra=tensor(views),tensor(yaw).reshape(n,1),tensor(focal).reshape(1,2).expand(n,-1),tensor(aux)
        new,_,visibility,quality=self.net(self.net.embed(feature).expand(n,-1),bs,src,dst,yd,fx,extra)
        old,_,_=self.old(self.old.embed(feature).expand(n,-1),bs,src,dst,yd,fx)
        nb,ob=[x.clip(0,1).cpu().numpy() for x in (new,old)]
        scores=(visibility.sigmoid()*quality.sigmoid()).cpu().numpy()
        legacy=view_values(ob)
        valid=(dst[:,2]>.08).cpu().numpy() & np.isfinite(scores)
        return (np.where(valid,scores,-1.),nb), (np.where(valid,legacy,-1.),ob)
