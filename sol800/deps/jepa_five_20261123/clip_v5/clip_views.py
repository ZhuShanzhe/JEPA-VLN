"""Cache text-aligned features of observed panoramas and private training teacher views."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


ROOT=Path(__file__).resolve().parents[2]
D=Path(__file__).resolve().parent
CK=Path(__import__("os").environ["ARCHIVED_CLIP_WEIGHTS"])
EXPECTED="da0baa37fb2211eee5729ab69ed587eb10d48f5b7076ceeed01552fc3d4cb4ee"
SAMPLES=(2,4,6,12,24)


def crops(rgb):
    h,w=rgb.shape[:2]
    side=round(.65*min(h,w))
    y=(h-side)//2
    return [Image.fromarray(x) for x in (rgb,rgb[y:y+side,:side],rgb[y:y+side,w-side:])]


def cache_file(sid):
    return hashlib.sha256(sid.encode()).hexdigest()+".npz"


def plain(q):
    import re
    q=re.sub(r"\.n\.\d+$","",q.strip().casefold()).replace("_"," ")
    return re.sub(r"\s+"," ",q).strip(".!? ")


class Clip:
    def __init__(self):
        import open_clip
        if hashlib.sha256(CK.read_bytes()).hexdigest()!=EXPECTED:
            raise ValueError("invalid official RN50 weights")
        self.net,_,self.prep=open_clip.create_model_and_transforms("RN50",pretrained=str(CK),device="cpu")
        self.net.eval()
        self.tokenize=open_clip.get_tokenizer("RN50")

    @torch.inference_mode()
    def images(self,rgb):
        # De-duplicate exact repeat frames within the union of a start and all its branches.
        seen={};unique=[];ids=[]
        for x in rgb:
            sha=hashlib.sha256(x.tobytes()).digest()
            if sha not in seen:
                seen[sha]=len(unique)
                unique.append(x)
            ids.append(seen[sha])
        features=[]
        for j in range(0,len(unique),8):
            batch=torch.stack([self.prep(image) for x in unique[j:j+8] for image in crops(x)])
            value=F.normalize(self.net.encode_image(batch).float(),dim=-1)
            features.append(value.reshape(-1,3,value.shape[-1]).half().numpy())
        return np.concatenate(features)[ids]

    @torch.inference_mode()
    def texts(self,qs):
        prompts=[str(x) for x in qs]
        text=self.tokenize(["a photo of a "+plain(q)+"." for q in prompts])
        vec=F.normalize(self.net.encode_text(text).float(),dim=-1).numpy()
        return dict(zip(prompts,vec))


def cache_start(encoder,start,dest):
    with np.load(start/"context.npz") as z:
        ctx=z["rgb"];plans=z["planned_actions"]
    if len(ctx)!=12:
        raise ValueError("supply actual historical headings for non-panorama data")
    f=[]
    for branch in range(len(plans)):
        with np.load(start/f"branch{branch:03d}.npz") as z:
            f.append(z["rgb"][np.asarray(SAMPLES)-1])
    union=np.concatenate([ctx,*f])
    values=encoder.images(union)
    tmp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,ctx=values[:12],teacher=values[12:].reshape(len(plans),len(SAMPLES),3,-1),
                        yaw=np.arange(12)*np.pi/6,actions=plans,samples=SAMPLES)
    os.replace(tmp,dest)


if __name__=="__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    cache=D/"views"
    cache.mkdir(exist_ok=True)
    net=Clip()
    starts=ROOT/"a_exploration/paired_branches_v2"
    pack=torch.load(ROOT/"mapping_runtime/pilots/jepa_round2_five_20261121/pack.pt",map_location="cpu",weights_only=True)
    qs=sorted({r["query"] for r in pack["records"] if r["source"]=="hssd"})
    np.savez_compressed(D/"words.npz",**net.texts(qs))
    count=0
    for f in sorted(starts.rglob("context.npz")):
        start=f.parent
        sid="hssd/"+str(start.relative_to(starts))
        dest=cache/cache_file(sid)
        if not dest.exists():
            cache_start(net,start,dest)
        count+=1
        if count%12==0:
            print("cached",count,flush=True)
    print("complete",count,flush=True)
