"""Fit on disjoint Habitat rooms with camera/exposure variation, locking the second test split."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
FIRST=HERE.parent/'native_bound_review_20261203'
sys.path.insert(0,str(FIRST))
from train_color_head import fit, metrics
from learned_color_head import score, color_features


def read(stage):
    folder=stage/'color_training_private'
    source=(folder/'manifest.jsonl').read_bytes()
    return [(folder,json.loads(l)) for l in source.splitlines() if l.strip()],hashlib.sha256(source).hexdigest()


def camera(rgb,rng):
    # A single response curve applies to the whole original render, including
    # any contextual neutral references. It never depends on the label or mask.
    s=np.arange(256)/255
    linear=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    exposure=2.**rng.uniform(-1.3,.7)
    temp=rng.uniform(-.15,.15); green=rng.uniform(-.035,.035)
    v=linear[:,None]*exposure*np.exp([temp,green,-temp])
    v=np.clip(v,0,1)**rng.uniform(.85,1.18)
    lut=np.rint(255*np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)).clip(0,255).astype(np.uint8)
    return np.stack([lut[rgb[:,:,c],c] for c in range(3)],axis=-1)


def evaluation(model, data):
    rows=[r for r,_ in data]
    p=np.array([float(score(model,v)) if v is not None else np.nan for _,v in data])
    return p,metrics(rows,p,model['reject'],model['accept'])


def main():
    old,oh=read(FIRST); new,nh=read(HERE)
    assert not {r['house'] for _,r in old}.intersection(r['house'] for _,r in new)
    splits={}
    for s in ('train','calibration','test'):
        # Original validation and test images have already been evaluated. Leave them out.
        splits[s]=[(p,r) for p,r in (old+new if s=='train' else new) if r['split']==s]
    train_recipes={tuple(r['intrinsic_srgb']) for _,r in splits['train']}
    cal_recipes={tuple(r['intrinsic_srgb']) for _,r in splits['calibration']}
    # Exclude any repeated albedo from the later split before reading images or scores.
    splits['calibration']=[(p,r) for p,r in splits['calibration'] if tuple(r['intrinsic_srgb']) not in train_recipes]
    splits['test']=[(p,r) for p,r in splits['test'] if tuple(r['intrinsic_srgb']) not in train_recipes|cal_recipes]
    rng=np.random.default_rng(61203)
    cv2.setNumThreads(1)
    sets={}; rawsets={}
    for s,rows in splits.items():
        items=[]; original=[]
        for folder,r in rows:
            rgb=cv2.cvtColor(cv2.imread(str(folder/r['rgb'])),cv2.COLOR_BGR2RGB)
            mask=cv2.imread(str(folder/r['mask']),0)>0
            v,_=color_features(rgb,mask);items.append((r,v));original.append((r,v))
            for j in range(2 if s=='train' else 1):
                v,_=color_features(camera(rgb,rng),mask);items.append((r,v))
        sets[s]=items;rawsets[s]=original
    train=[(r,v) for r,v in sets['train'] if v is not None]
    group=lambda r:(r['label'],r['house'],r['material'])
    counts=Counter(group(r) for r,v in train); labels=Counter(k[0] for k in counts)
    weights=np.array([.5/(labels[r['label']]*counts[group(r)]) for r,v in train])
    model=fit(np.stack([v for r,v in train]),np.array([r['label'] for r,v in train]),weights)
    model.update(reject=0.,accept=1.)
    p,_=evaluation(model,sets['calibration'])
    y=np.array([r['label'] for r,v in sets['calibration']]); f=np.array([r['family'] for r,v in sets['calibration']])
    def ok(t):
        return (p[y==0]>=t).mean()<=.02 and all((p[(y==0)&(f==v)]>=t).mean()<=.05 for v in set(f[y==0]))
    model['accept']=round(float(next((t for t in np.arange(.6,1,.005) if ok(t)),1.)),5)
    model['reject']=round(float(next((t for t in np.arange(.4,0,-.005) if (p[y==1]<=t).mean()<=.02),0.)),5)
    result={'manifests':[oh,nh],'thresholds':[model['reject'],model['accept']],'splits':{}}
    for s,items in rawsets.items():
        p,stats=evaluation(model,items)
        stats['houses']=len({r['house'] for r,v in items})
        stats['family']={}
        for f in sorted({r['family'] for r,v in items}):
            ix=[i for i,(r,v) in enumerate(items) if r['family']==f]
            stats['family'][f]=metrics([items[i][0] for i in ix],p[ix],model['reject'],model['accept'])
        result['splits'][s]=stats
    result['augmented_test_including_originals']=evaluation(model,sets['test'])[1]
    with (HERE/'color_head.json').open('x') as stream:json.dump(model,stream)
    result['weight_sha256']=hashlib.sha256((HERE/'color_head.json').read_bytes()).hexdigest()
    (HERE/'training_report.json').write_text(json.dumps(result,indent=2))
    print(result['splits']['test'],result['thresholds'])


if __name__=='__main__': main()
