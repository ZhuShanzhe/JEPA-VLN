"""Encode frozen current and two future visual targets in separate arrays."""
import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/name) for name in ("detour_jepa_20261130","pose_horizon_20261128","layout_map_bridge_20261129")]
from detour_ranker import describe_candidate
from layout_model import encode_current,sketch
from layout_memory import OccupancyPatch
from long_data import FrozenImageEncoder


def encode(folder, enc):
    out = HERE/"private_encoded"/(folder.name+".npz")
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        return
    groups = json.loads((folder/"index.json").read_text())
    split,house = folder.name.split("_",1)
    source = ROOT/"new_view_20261129"/("private_render_blind60" if split=="blind" else "private_render")/folder.name
    names = set()
    for g in groups:
        i=g["i"]
        names.update((source/f"{i}_source.jpg", source/f"{i}_crop.jpg"))
        for row in g["rows"]:
            if row["teacher"]:
                names.update(folder/(row["teacher"]+"_"+s+".jpg") for s in ("target","context"))
    names=sorted(names)
    embeddings={}
    for j in range(0,len(names),64):
        batch=names[j:j+64]
        imgs=[]
        for p in batch:
            with Image.open(p) as im:
                imgs.append(np.asarray(im.convert("RGB")))
        embeddings.update(zip(batch,enc.encode(imgs)))
    xs,ys,zs,ids=[],[],[],[]
    for g in groups:
        i=g["i"]
        with np.load(folder/f"{i}_map.npz") as m:
            box,anchor=m["box"],m["anchor"]
            patch=OccupancyPatch(0.,0.,house,0,0)
            patch.cells[:]=m["cells"]
        c=encode_current(np.r_[embeddings[source/f"{i}_source.jpg"],embeddings[source/f"{i}_crop.jpg"]],anchor,box)
        for row in g["rows"]:
            acts=tuple(row["actions"])
            feat=describe_candidate(acts,patch,np.zeros(2),0.,anchor,box)
            xs.append(np.r_[c,feat])
            reach=bool(row["reach"])
            clear=reach and row["pixels"]>=369
            near=reach and row["depth"] is not None and row["depth"]<=2.
            ys.append([reach,clear,near,clear and near])
            teach=row["teacher"]
            zs.append(np.r_[sketch(embeddings[folder/(teach+"_target.jpg")]),sketch(embeddings[folder/(teach+"_context.jpg")])] if teach else np.zeros(48))
            ids.append([i,g["oid"],len(acts),row["cost"],acts.count(1),row["pixels"],row["other_pixels"],bool(teach)])
    dst=out.with_suffix(".part.npz")
    np.savez_compressed(dst,x=np.asarray(xs,np.float32),y=np.asarray(ys,np.float32),z=np.asarray(zs,np.float32),ids=np.asarray(ids,np.int32))
    dst.replace(out)
    print(folder.name,len(groups),len(xs),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    enc=FrozenImageEncoder(ROOT)
    for fn in sorted((HERE/"private_data").glob("*/index.json")):
        encode(fn.parent,enc)
