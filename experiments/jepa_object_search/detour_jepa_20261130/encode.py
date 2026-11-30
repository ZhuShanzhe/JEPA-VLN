"""Bind identical observation-only inputs to all four policy comparisons, one immutable shard per house."""
import argparse
import json
import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np
from detour_ranker import ROOT,HERE,describe_candidate
sys.path[:0]=[str(ROOT/p) for p in ("pose_horizon_20261128","layout_map_bridge_20261129")]
from layout_model import encode_current,sketch
from layout_memory import OccupancyPatch
from long_data import FrozenImageEncoder


def build(folder,enc):
    split,house=folder.name.split("_",1)
    dst=HERE/"private_encoded"/(folder.name+".npz")
    if dst.is_file():return
    groups=json.loads((folder/"index.json").read_text());dst.parent.mkdir(exist_ok=True)
    src=folder/"sources" if split=="extra" else ROOT/"new_view_20261129"/("private_render_blind60" if split=="blind" else "private_render")/folder.name
    images={}
    names=sorted({folder/row["future"] for g in groups for row in g["rows"]}|
                 {folder/f"{g['group']}_current.jpg" for g in groups}|{src/f"{g['group']}_crop.jpg" for g in groups})
    for s in range(0,len(names),48):
        files=names[s:s+48];items=[]
        for f in files:
            with Image.open(f) as im:items.append(np.asarray(im.convert("RGB")))
        images.update(zip(files,enc.encode(items).astype(np.float32)))
    X=[];XC=[];Y=[];Z=[];info=[];meta=[]
    for g in groups:
        i=g["group"];current=images[folder/f"{i}_current.jpg"];crop=images[src/f"{i}_crop.jpg"]
        with np.load(folder/f"{i}_map.npz") as a:
            xy,yaw,anc,box=a["xy"],float(a["yaw"]),a["anchor"],a["box"]
            patch=OccupancyPatch(*xy,house,0,0);patch.cells[:]=a["cells"]
        fc=encode_current(np.r_[current,crop],anc,box)
        ec=encode_current(np.r_[current,np.zeros(1024)],np.zeros(3),np.zeros(5))
        for row in g["rows"]:
            acts=tuple(row["actions"])
            X.append(np.r_[fc,describe_candidate(acts,patch,xy,yaw,anc,box)])
            XC.append(np.r_[ec,describe_candidate(acts,patch,xy,yaw)])
            Y.append([row["reached"],row["first"]>0,row["clear"]>0,row["novel"]>0,row["cost"]/28])
            Z.append(sketch(images[folder/row["future"]]-current))
            info.append([i,len(acts),acts.count(1),row["cost"],row["first"],row["clear"],row["novel"],row["peak_pixels"],row["surface_gain"]])
            meta.append([("turn","straight","bend","two_bends").index(row["kind"]),g["pan_max"],g["initial_px"]])
    tmp=dst.with_suffix(".part.npz")
    np.savez_compressed(tmp,X=np.asarray(X,np.float32),XC=np.asarray(XC,np.float32),Y=np.asarray(Y,np.float32),Z=np.asarray(Z,np.float32),
        info=np.asarray(info,np.int32),meta=np.asarray(meta,np.int32))
    tmp.replace(dst);print(folder.name,len(groups),len(X),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("split",choices=["train","blind"]);a=p.parse_args()
    enc=FrozenImageEncoder(ROOT)
    for folder in sorted((HERE/"private_data").iterdir()):
        if folder.name.split("_",1)[0] in (("train","extra") if a.split=="train" else ("blind",)) and (folder/"index.json").exists():
            build(folder,enc)
