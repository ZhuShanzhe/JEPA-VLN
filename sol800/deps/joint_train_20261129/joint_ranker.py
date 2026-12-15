"""Predict future visual features for candidate positions and terminal headings."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent


class JointHead(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.hidden=nn.Sequential(nn.Linear(dim,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,48),nn.GELU())
        self.future=nn.Linear(48,24)
        self.out=nn.Sequential(nn.Linear(48,32),nn.GELU(),nn.Linear(32,2))

    def forward(self,x):
        future=self.future(self.hidden(x))
        return future,self.out(torch.cat((future,x[:,-24:]),dim=1))


class JointRanker:
    def __init__(self,checkpoint=None):
        pack=torch.load(checkpoint or HERE/"private_joint.pt",weights_only=True,map_location="cpu")
        self.mu,self.sd=pack["mu"],pack["sd"]
        self.net=JointHead(len(self.mu))
        self.net.load_state_dict(pack["weights"])
        self.net.eval()

    @torch.inference_mode()
    def score(self,current,features):
        features=np.asarray(features,np.float32)
        if features.ndim!=2 or features.shape[1]!=24:
            raise ValueError("joint candidate features must have 24 columns")
        if not len(features): return np.empty(0,np.float32)
        ctx=np.repeat(np.asarray(current,np.float32)[None],len(features),axis=0)
        x=torch.from_numpy(np.column_stack((ctx,features)))
        p=self.net(((x-self.mu)/self.sd).clamp(-6,6))[1].sigmoid()
        return (p[:,0]**2*p[:,1]).numpy()
