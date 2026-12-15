"""Frozen CLIP crop check. Background classes are explicit alternatives."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from identity_evidence import VOCAB

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"jepa_five_20261123/clip_v5"))
from clip_views import Clip


class Semantic:
    def __init__(self):
        import torch
        torch.set_num_threads(1)
        self.clip=Clip()
        self.bank=np.array(list(self.clip.texts(VOCAB).values()))

    def score(self,image,box,label):
        import torch
        import torch.nn.functional as F
        cx,cy=(box[:2]+box[2:])*.5
        wh=(box[2:]-box[:2])*.5
        views=[]
        for factor in (.85,1.12):
            a,b=np.maximum((cx,cy)-wh*factor,0).astype(int)
            c,d=np.minimum((cx,cy)+wh*factor,518).astype(int)
            views.append(self.clip.prep(Image.fromarray(image[b:d,a:c])))
        with torch.inference_mode():
            vec=F.normalize(self.clip.net.encode_image(torch.stack(views)).float(),dim=-1).numpy()
        sims=vec@self.bank.T
        idx=VOCAB.index(label)
        best=sims.argmax(1)
        margin=sims[np.arange(2),best]-sims[:,idx]
        return dict(strong_conflict=bool(best[0]==best[1] and int(best[0])!=idx and min(margin)>=.055),
                    competing=VOCAB[int(best[0])],minimum_margin=round(float(min(margin)),4))
