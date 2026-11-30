"""Deployment-side inputs. No downstream observations or simulator labels are read here."""
import numpy as np
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/p) for p in ("joint_pose_20261129","layout_detour_20261129","layout_map_bridge_20261129","pose_horizon_20261128","detour_jepa_20261130")]
from detour_ranker import describe_candidate
from layout_memory import OccupancyPatch
from layout_model import encode_current
from layout_paths import path
from routes import choices


def proposal_inputs(image_vector,cells):
    patch=OccupancyPatch(0,0,"local",0,0)
    if cells.shape!=patch.cells.shape:
        raise ValueError("map dimensions differ")
    patch.cells[:]=cells
    anchor=np.zeros(3)
    box=np.zeros(5)
    current=encode_current(np.r_[image_vector,np.zeros_like(image_vector)],anchor,box)
    descriptors=[]
    admitted=[]
    for family,plan in choices():
        descriptors.append(describe_candidate(plan,patch,np.zeros(2),0.))
        ends=path(plan)
        starts=np.vstack((np.zeros(2),ends[:-1]))
        mid=.5*(starts+ends)
        pts=np.vstack((ends,mid))
        sample=patch.query(pts[:,0],pts[:,1])
        # Previously unseen surfaces may be around a corner. Future UNKNOWN cells
        # permit a proposal only; movement requires new, local clearance at every step.
        prefix=patch.query([mid[0,0],ends[0,0]],[mid[0,1],ends[0,1]])
        admitted.append(bool(np.all(prefix==1) and not (sample==2).any()))
    return current,np.asarray(descriptors),np.asarray(admitted)


def encode():
    import torch
    from long_data import FrozenImageEncoder
    from prior_cues_score import visual_input
    torch.set_num_threads(2)
    encoder=FrozenImageEncoder()
    for p in sorted((HERE/"private").glob("*/routes.npz")):
        with np.load(p) as d:
            v=encoder.encode([visual_input(img) for img in d["rgb"]])
            x,f,m=zip(*(proposal_inputs(vec.astype(np.float32),cells) for vec,cells in zip(v,d["cells"])))
        np.savez_compressed(p.parent/"inputs.npz",current=np.stack(x),features=np.stack(f),admitted=np.stack(m))
    print("encoded",len(list((HERE/"private").glob("*/inputs.npz"))))

if __name__=="__main__":
    encode()
