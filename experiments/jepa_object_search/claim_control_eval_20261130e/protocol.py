"""Freeze the existing panel and export only the data available to the scorer."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
HSSD=ROOT/"verification_view_20261130c"
HM=ROOT/"verify_pose_transfer_20261130c"
CASES=HERE/"private_inputs"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_once(path,data):
    value=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    if path.exists():
        assert path.read_text()==value,path
        return
    path.write_text(value)


def main():
    os.umask(0o077);CASES.mkdir(exist_ok=True)
    training=json.loads((HSSD/"training.json").read_text())
    train=sorted((HSSD/"private_encoded").glob("train_*.npz"))
    blind=sorted((HSSD/"private_encoded").glob("blind_*.npz"))
    assert len(train)==12 and len(blind)==3
    assert not {p.stem[6:] for p in train}&{p.stem[6:] for p in blind}
    assert [digest(p) for p in train]==training["training_data_sha256"]
    files=[HSSD/n for n in ("verification_ranker.py","collect.py","encode.py","train.py","training.json","evaluate.py","heldout.json")]
    files += [HM/n for n in ("collect.py","check.py","scoring.py","pose_menu.py","execution.py","history.json","execution.json")]
    files += [ROOT/"most_full_trace_audit_20261130c/paired.json",*train,*blind]
    for model in ("verification","direct"):
        path=HSSD/f"private_{model}.pt"
        assert digest(path)==training["arms"][model]["sha256"]
        files.append(path)
    layout=[]
    for house,path in enumerate(blind):
        with np.load(path) as store:
            x=store["x"];assert x.shape[1]==88 and not len(x)%79
            shared=x.reshape(-1,79,88)
            assert np.array_equal(shared[:,:,:56],np.repeat(shared[:,:1,:56],79,axis=1))
        dest=CASES/f"hssd_{house}.npy";np.save(dest,shared)
        layout.append(dict(house=house,groups=len(shared)))
    for house in range(5):
        folder=HM/"private"/str(house)
        starts=json.loads((folder/"starts.json").read_text());files.append(folder/"starts.json")
        for i,_ in enumerate(starts):
            path=folder/f"{i}.npz";files.append(path)
            with np.load(path) as store:
                np.savez_compressed(CASES/f"hm_{house}_{i}.npz",**{k:store[k] for k in ("rgb","crop","box","anchor","cells")})
            for model in ("jepa","direct","old","shortest"):
                prior=folder/f"{i}.{model}.json"
                if prior.exists():files.append(prior)
        files.append(folder/"history.json")
    original={str(f.relative_to(ROOT)):digest(f) for f in sorted(files)}
    origin=hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest()
    write_once(HERE/"private_frozen_sources.json",original)
    write_once(HERE/"freeze.json",dict(source_hash=origin,total_source_files=len(original),
        train_houses=len(train),hssd_heldout=layout,hm_start_counts=[len(list(CASES.glob(f"hm_{i}_*.npz"))) for i in range(5)],
        hssd_choices=79,hm_action_budget=6,hssd_action_budget=24,
        reported_scores_already_known=True,preexisting_training_weights=training["arms"]["verification"]["sha256"],
        direct_checkpoint=training["arms"]["direct"]["sha256"],
        input_fields={"hssd":["current_56","candidate_32"],"hm3d":["rgb","crop","box","anchor","cells"]}))


if __name__=="__main__":main()
