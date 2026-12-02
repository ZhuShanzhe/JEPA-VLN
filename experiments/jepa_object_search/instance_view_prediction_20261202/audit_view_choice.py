"""Do future-box predictions select better-framed visible views from the same camera options?"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from instance_view_worker import framing
from prediction import ViewLocationPredictor
from train_prediction import build

HERE = Path(__file__).resolve().parent


def true_quality_of_pick(predicted, observed):
    best = np.isclose(predicted, predicted.max(), rtol=0, atol=1e-7)
    return float(observed[best].mean())


@torch.inference_mode()
def audit():
    torch.set_num_threads(2)
    data, raw = build()
    d = data['test']
    src, _, box, position, camera, yaw, focal, label = d[:8]
    predictor = ViewLocationPredictor(HERE/'view_location.pt').net
    prediction, _, prior = predictor(predictor.embed(raw)[src],box,position,camera,yaw,focal)
    quality = {name:framing(b.numpy()) for name,b in [('joint',prediction),('geometry',prior),('observed',label)]}
    indices = defaultdict(list)
    for i, idx in enumerate(src.tolist()):
        indices[(d[8][i],d[9][i],idx)].append(i)
    groups = defaultdict(list)
    for (cohort,house,_),rows in indices.items():
        if len(rows)<2:continue
        observed = quality['observed'][rows]
        values = {name:true_quality_of_pick(quality[name][rows],observed) for name in ('joint','geometry')}
        values.update(uniform=float(observed.mean()),oracle=float(observed.max()))
        groups[cohort].append((house,values))
        groups['all'].append((house,values))
    results = {}
    for cohort, entries in groups.items():
        by_house = defaultdict(list)
        for house,values in entries:
            by_house[house].append(values['joint']-values['geometry'])
        differences = np.array([np.mean(v) for v in by_house.values()])
        rng = np.random.default_rng(208)
        boot = rng.choice(differences, size=(10000,len(differences)),replace=True).mean(axis=1)
        results[cohort] = dict(sources=len(entries),houses=len(differences),
            mean_observed_framing={k:round(float(np.mean([d[k] for _,d in entries])),5) for k in entries[0][1]},
            house_mean_joint_minus_geometry=round(float(differences.mean()),5),
            house_bootstrap_95=np.round(np.quantile(boot,[.025,.975]),5).tolist())
    out = dict(protocol='For each held-out source with at least two known same-instance visible future views, both alternatives rank exactly the same candidates using the deployed framing function alone. Measured utility uses the annotated future box. Ties get the mean measured utility. Reachability, action cost, occlusion and native navigation reports are outside this test.',cohorts=results)
    (HERE/'view_choice_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(results))


if __name__=='__main__':
    audit()
