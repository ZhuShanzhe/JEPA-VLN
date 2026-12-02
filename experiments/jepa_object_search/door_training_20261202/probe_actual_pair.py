"""Retest the previously observed true pair without fitting on it."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("jepa_reid_v20/model","jepa_reid_v20/adapter")]
from reid_model import load_matcher, mask_context, preprocess
from regions import crop_evidence


if __name__=="__main__":
    torch.set_num_threads(4)
    pair=np.load(ROOT/"door_second_view_20261202/private_pair.npz")
    original=ROOT/"jepa_reid_v20/model/jepa.pt"
    m=load_matcher(ROOT,original,"cpu")
    crops=[crop_evidence(pair["first"].tobytes(),pair["used"][0]),
           crop_evidence(pair["second"].tobytes(),pair["used"][1]),
           crop_evidence(pair["second"].tobytes(),pair["oracle"][1])]
    with torch.inference_mode():
        features=m.encoder(torch.stack([preprocess(a) for a,_,_ in crops]),
                           torch.stack([preprocess(mask_context(b,c)) for _,b,c in crops]))
        angle=torch.tensor([float(pair["yaw"])])
        results={}
        for name,path in (("before",original),("after",HERE/"door_jepa.pt")):
            saved=torch.load(path,weights_only=True,map_location="cpu")
            m.head.load_state_dict(saved["state_dict"])
            val=lambda i: m.head(features[0:1],features[i:i+1],angle)[0].sigmoid().item()
            results[name]=dict(actual_crop_score=val(1),full_second_crop_score=val(2),
                               threshold=saved["threshold"])
    print(json.dumps(results,indent=2))
