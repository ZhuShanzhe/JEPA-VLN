"""Action-conditioned prediction of travel, first evidence, a clear view and previously unseen surfaces."""
import math
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("joint_pose_20261129","layout_detour_20261129")]
from joint_features import describe_joint
from layout_paths import axes,path

NAMES=("reach","reveal","clear","new_region","cost")


def describe_candidate(plan,patch,xy,yaw,goal_local=None,box=None):
    if goal_local is None or box is None:
        goal_local,box=np.zeros(3),np.zeros(5)
    old=describe_joint(tuple(plan),patch,xy,yaw,goal_local,box)
    points=path(tuple(plan))
    end_local=points[-1] if len(points) else np.zeros(2)
    end=end_local@axes(yaw)+xy
    terminal=yaw+(plan.count(2)-plan.count(3))*np.pi/6
    def cone(origin,head):
        angles=head+np.radians(np.array([-36,-18,0,18,36]))
        ray=np.stack([-np.sin(angles),np.cos(angles)],axis=-1)
        pts=origin+ray[:,None,:]*np.array([.35,.8,1.35,2.,3.])[None,:,None]
        return patch.query(pts[:,:,0],pts[:,:,1])
    a,b=cone(xy,yaw),cone(end,terminal)
    # Unknown space behind an already mapped blocking cell is not directly visible from the proposed endpoint.
    ahead=np.cumsum(b==2,axis=1)==0;from_start=np.cumsum(a==2,axis=1)==0
    dist=np.linalg.norm(end_local);geo=.25*len(points)
    visible_unknown=np.mean((b==0)&ahead)
    ext=[1.,min((geo-dist)/2.,2.),np.mean(b==2),visible_unknown,
         visible_unknown-np.mean((a==0)&from_start),np.mean(b[0]!=b[-1]),np.mean(b[:,0]==2),min(geo/4,2.)]
    return np.r_[old,ext].astype(np.float32)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(88,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48),nn.GELU())
        self.future=nn.Linear(48,24)
        self.out=nn.Sequential(nn.Linear(56,32),nn.GELU(),nn.Linear(32,5))

    def forward(self,x):
        z=self.future(self.hidden(x))
        return z,self.out(torch.cat([z,x[...,-32:]],dim=-1))


def utility(p,mode):
    # Fixed before holdout. First evidence and clear views are useful only for a previously identified target.
    r,f,c,n,cost=p.unbind(-1)
    if mode=="explore":return r*(.94*n+.06)-.045*cost
    if mode=="track":return r*(.31*f+.52*c+.12*n+.05)-.045*cost
    raise ValueError("mode must be track or explore")


class DetourRanker:
    def __init__(self,checkpoint=None):
        c=torch.load(checkpoint or HERE/"private_detour.pt",map_location="cpu",weights_only=True)
        self.net=Head().eval();self.net.load_state_dict(c["weights"])
        self.mu,self.sd=c["mu"],c["sd"]

    def inputs(self,current,features,mode=None):
        f=np.asarray(features,dtype=np.float32);c=np.asarray(current,dtype=np.float32).copy()
        if c.shape!=(56,) or f.ndim!=2 or f.shape[1] not in (24,32) or not np.isfinite(c).all() or not np.isfinite(f).all():
            raise ValueError("expected a finite 56-vector and an N by 24/32 feature array")
        if mode is None:mode="explore" if np.max(np.abs(c[24:]))<.0001 else "track"
        if mode=="explore" and np.max(np.abs(c[24:]))>=.0001:
            raise ValueError("exploration requires a current frame with the crop, target anchor and box zeroed")
        if f.shape[1]==24:f=np.column_stack([f,np.zeros((len(f),8),np.float32)])
        x=torch.from_numpy(np.column_stack((np.repeat(c[None],len(f),axis=0),f)))
        return ((x-self.mu)/self.sd).clamp(-6,6),mode

    @torch.inference_mode()
    def predict(self,current,features,mode=None):
        x,_=self.inputs(current,features,mode)
        p=self.net(x)[1].sigmoid().numpy()
        return {s:p[:,i] for i,s in enumerate(NAMES)}

    @torch.inference_mode()
    def score(self,current,features,mode=None):
        x,mode=self.inputs(current,features,mode)
        return utility(self.net(x)[1].sigmoid(),mode).numpy()
