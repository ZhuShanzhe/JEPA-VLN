"""Policy pass. Receives only cue/current observations and candidate geometry; emits decisions before scoring."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/n) for n in ("verify_pose_transfer_20261130c","verification_view_20261130c")]
from verification_ranker import VerificationRanker
from scoring import DetourRanker,FrozenImageEncoder,features
from protocol import CASES,write_once


def main():
    torch.set_num_threads(2)
    jepa=VerificationRanker()
    direct=VerificationRanker(ROOT/"verification_view_20261130c/private_direct.pt")
    result={"hssd":{},"hm":{}}
    for f in sorted(CASES.glob("hssd_*.npy")):
        values=np.load(f);choices=[]
        for x in values:
            current=x[0,:56];menu=x[:,56:]
            choices.append({m:int(np.argmax(model.score(current,menu)["utility"])) for m,model in (("jepa",jepa),("direct",direct))})
        result["hssd"][f.stem.split("_")[1]]=choices
    old=DetourRanker();encoder=FrozenImageEncoder()
    for f in sorted(CASES.glob("hm_*.npz")):
        with np.load(f) as packet:
            assert set(packet.files)=={"rgb","crop","box","anchor","cells"}
            current,x,plans,admit=features(*(packet[k] for k in ("rgb","crop","box","anchor","cells")),encoder)
        ids=np.flatnonzero(admit & np.array([len(p)<=6 for p in plans]))
        scores={"jepa":jepa.score(current,x)["utility"],"direct":direct.score(current,x)["utility"],
                "old":old.score(current,x,mode="track"),"shortest":-np.array([len(p) for p in plans])}
        row={}
        for name,s in scores.items():
            assert np.isfinite(s).all()
            row[name]=list(plans[ids[np.argmax(s[ids])]]) if len(ids) else None
        result["hm"][f.stem[3:]]=row
    dest=HERE/"private_predictions.json";write_once(dest,result)
    write_once(HERE/"prediction_hash.json",{"sha256":hashlib.sha256(dest.read_bytes()).hexdigest()})


if __name__=="__main__":main()
