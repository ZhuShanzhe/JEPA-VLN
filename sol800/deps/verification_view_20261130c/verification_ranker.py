"""Rank candidate views for one observed and unresolved instance."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
NAMES = ("reach", "clear", "near", "joint")


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = nn.Sequential(nn.Linear(88,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,96),nn.GELU())
        self.future = nn.Linear(96,48)
        self.values = nn.Sequential(nn.Linear(80,64),nn.GELU(),nn.Linear(64,4))

    def forward(self, x):
        z = self.future(self.predictor(x))
        return z, self.values(torch.cat((z,x[..., -32:]),dim=-1))


class VerificationRanker:
    def __init__(self, checkpoint=None):
        pack = torch.load(checkpoint or HERE/"private_verification.pt",map_location="cpu",weights_only=True)
        self.net = Head().eval()
        self.net.load_state_dict(pack["weights"])
        self.mu,self.std=pack["mu"],pack["std"]

    @torch.inference_mode()
    def score(self, current, features):
        c,f = np.asarray(current,np.float32),np.asarray(features,np.float32)
        if c.shape!=(56,) or f.ndim!=2 or f.shape[1]!=32 or not np.isfinite(c).all() or not np.isfinite(f).all():
            raise ValueError("expected finite current[56] and candidate[N,32]")
        x = torch.from_numpy(np.column_stack((np.repeat(c[None],len(f),axis=0),f)))
        prob = self.net(((x-self.mu)/self.std).clamp(-6,6))[1].sigmoid().numpy()
        result = {name:prob[:,i] for i,name in enumerate(NAMES)}
        result["utility"] = result["joint"]
        return result
