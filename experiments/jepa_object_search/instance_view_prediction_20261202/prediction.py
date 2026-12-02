"""Action-conditioned future DINO embedding and object region, using source evidence only."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def geometry(box, src, dst, yaw, focal):
    def project(p):
        return .5 + torch.stack((p[:,0],-p[:,1]),1)*focal/p[:,2:].clamp_min(.10)
    size=(box[:,2:]-box[:,:2]).clamp(.005,1.)
    source_center=(box[:,:2]+box[:,2:])/2
    ratio=(src[:,2:]/dst[:,2:].clamp_min(.10)).clamp(.16,6.)
    # Transfer the measured anchor's within-box offset and apparent source size.
    center=project(dst)+(source_center-project(src))*ratio
    extent=(size*ratio).clamp(.005,2.)
    prior=torch.cat([center-extent/2,center+extent/2],1)
    geom=torch.cat([box,src.clamp(-8,8)/4,dst.clamp(-8,8)/4,yaw.sin(),yaw.cos(),
                    focal,project(src).clamp(-1,2),project(dst).clamp(-1,2),ratio.log()],1)
    return geom,center,extent,prior


class JointHead(nn.Module):
    def __init__(self):
        super().__init__()
        gen=torch.Generator().manual_seed(208)
        # A frozen independent projection bounds CPU inference cost and keeps target features fixed.
        basis=torch.linalg.qr(torch.randn(768,64,generator=gen)).Q
        self.register_buffer('basis',basis)
        self.trunk=nn.Sequential(nn.Linear(83,112),nn.LayerNorm(112),nn.GELU(),
                                 nn.Linear(112,96),nn.GELU())
        self.future=nn.Linear(96,64)
        self.location=nn.Sequential(nn.Linear(160,64),nn.GELU(),nn.Linear(64,4))
        nn.init.zeros_(self.future.weight)
        nn.init.zeros_(self.future.bias)
        nn.init.zeros_(self.location[-1].weight)
        nn.init.zeros_(self.location[-1].bias)

    def embed(self,cl):
        return F.normalize(cl[:,:768].float()@self.basis,dim=-1)

    def forward(self,z,box,src,dst,yaw,focal):
        g,center,size,prior=geometry(box,src,dst,yaw,focal)
        hidden=self.trunk(torch.cat([z*8,g],1))
        future=F.normalize(z+self.future(hidden)*.125,dim=-1)
        offset=self.location(torch.cat([hidden,future*8],1))
        c=center+offset[:,:2].tanh()*.16
        s=size*torch.exp(offset[:,2:].tanh()*1.1)
        return torch.cat([c-s/2,c+s/2],1),future,prior


class ViewLocationPredictor:
    def __init__(self,weights_path=None):
        path=Path(weights_path) if weights_path is not None else Path(__file__).with_name('view_location.pt')
        ck=torch.load(path,weights_only=True,map_location='cpu')
        self.net=JointHead().eval()
        self.net.load_state_dict(ck['state'])

    @torch.inference_mode()
    def predict_batch(self,source_cls,source_box,source_anchor,candidate_anchors,yaw_delta_rad,focal_xy):
        def tensor(x):
            return torch.as_tensor(x,dtype=torch.float32,device='cpu')
        dst=tensor(candidate_anchors).reshape(-1,3)
        n=len(dst)
        box=tensor(source_box).reshape(-1,4).expand(n,-1)
        src=tensor(source_anchor).reshape(-1,3).expand(n,-1)
        focal=tensor(focal_xy).reshape(-1,2).expand(n,-1)
        yaw=tensor(yaw_delta_rad).reshape(-1,1).expand(n,-1)
        cls=tensor(source_cls).flatten().unsqueeze(0)
        assert cls.shape[1]>=768
        finite=torch.isfinite(torch.cat([dst,box,src,yaw,focal],1)).all(1)
        valid=finite & (dst[:,2]>.1) & (src[:,2]>.1) & (focal>0).all(1)
        valid &= torch.isfinite(cls).all() & (cls[:,:768].norm()>1e-7) & (box[:,2:]>box[:,:2]).all(1)
        z=self.net.embed(cls.nan_to_num()).expand(n,-1)
        out,future,prior=self.net(z,box.nan_to_num(),src.nan_to_num(),dst.nan_to_num(),yaw.nan_to_num(),focal.nan_to_num())
        out=out.clamp(0,1)
        valid &= (out[:,2:]>out[:,:2]).all(1)
        return dict(boxes=out.numpy(),centers=((out[:,:2]+out[:,2:])/2).numpy(),
                    projection_boxes=prior.clamp(0,1).numpy(),valid=valid.numpy(),
                    future_embeddings=future.numpy())
