"""Action-conditioned scorer for alternate views of the same source instance after a blockage."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parent/"layout_detour_20261129"
sys.path.insert(0,str(ORIGINAL))
from layout_model import learned_net


class BlockedRanker:
    def __init__(self, checkpoint=None):
        w=torch.load(checkpoint or HERE/"private_blocked.pt",weights_only=True,map_location="cpu")
        self.mu,self.sd=w["mu"],w["sd"]
        self.net=learned_net(len(self.mu))
        self.net.load_state_dict(w["weights"])
        self.net.eval()

    @torch.inference_mode()
    def score(self, current, features):
        """Return a monotone utility from P(reach) and P(visible | reach), shaped [routes]."""
        features=np.asarray(features,np.float32)
        current=np.asarray(current,np.float32)
        x=np.concatenate((np.repeat(current[None],len(features),axis=0),features),axis=1)
        probabilities=self.net(((torch.from_numpy(x)-self.mu)/self.sd).clamp(-6,6))[1].sigmoid()
        return (probabilities[:,0]**2*probabilities[:,1]).numpy()
