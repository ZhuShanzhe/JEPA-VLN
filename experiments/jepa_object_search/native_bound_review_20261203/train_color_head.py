"""Fit and calibrate a small material-color classifier from labelled multi-light renders."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from learned_color_head import FEATURE_VERSION, color_features, score

HERE=Path(__file__).resolve().parent
DATA=HERE/'color_training_private'


def fit(x,y,weights):
    center=np.mean(x,axis=0); scale=np.maximum(np.std(x,axis=0),.04)
    x=np.clip((x-center)/scale,-6,6)
    d=x.shape[1]; h=12
    rng=np.random.default_rng(1701)
    def unpack(t):
        return t[:d*h].reshape(d,h),t[d*h:d*h+h],t[-h-1:-1],t[-1]
    def objective(t):
        a,b,c,e=unpack(t)
        hidden=np.tanh(x@a+b); z=hidden@c+e
        loss=weights@(np.logaddexp(0,z)-y*z)
        reg=.003
        g=weights*(expit(z)-y)
        back=g[:,None]*c*(1-hidden**2)
        return loss+reg*(np.sum(a*a)+c@c)/2,np.r_[(x.T@back+reg*a).ravel(),
                      back.sum(0),hidden.T@g+reg*c,g.sum()]
    initial=np.r_[rng.normal(0,.15,d*h),np.zeros(h),rng.normal(0,.15,h),0]
    opt=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':650,'ftol':1e-9})
    if not np.isfinite(opt.fun) or not opt.success:raise RuntimeError(str(opt.message))
    a,b,c,e=unpack(opt.x)
    return dict(features=FEATURE_VERSION,center=center.tolist(),scale=scale.tolist(),w1=a.tolist(),
                b1=b.tolist(),w2=c.tolist(),b2=float(e))


def metrics(rows,p,low,high):
    y=np.array([r['label'] for r in rows]); good=np.isfinite(p)
    yes=good&(p>=high); no=good&(p<=low)
    stats=dict(n=len(y),positive=int(y.sum()),negative=int((y==0).sum()),
               true_accept=int((yes&(y==1)).sum()),false_accept=int((yes&(y==0)).sum()),
               true_reject=int((no&(y==0)).sum()),false_reject=int((no&(y==1)).sum()),
               abstain=int((~(yes|no)).sum()))
    return stats


def main():
    source=(DATA/'manifest.jsonl').read_bytes()
    rows=[json.loads(line) for line in source.splitlines() if line.strip()]
    assert {r['split'] for r in rows}=={'train','calibration','test'}
    samples={}
    for k in ('house','material','rgb'):
        groups={s:{r[k] for r in rows if r['split']==s} for s in ('train','calibration','test')}
        assert sum(map(len,groups.values()))==len(set.union(*groups.values())),k
    recipes={s:{tuple(r['intrinsic_srgb']) for r in rows if r['split']==s} for s in ('train','calibration','test')}
    assert sum(map(len,recipes.values()))==len(set.union(*recipes.values())),'material color crosses splits'
    hashes={}
    for s in ('train','calibration','test'):
        sub=[r for r in rows if r['split']==s]
        assert {r['label'] for r in sub}=={0,1}
        xx=[]
        for r in sub:
            raw=(DATA/r['rgb']).read_bytes()
            digest=hashlib.sha256(raw).digest()
            assert hashes.setdefault(digest,s)==s,'duplicate image across splits'
            mask=cv2.imread(str(DATA/r['mask']),cv2.IMREAD_GRAYSCALE)
            assert mask is not None,r['mask']
            feat,_=color_features(raw,mask>0)
            xx.append(feat)
        samples[s]=(sub,xx)
    sub,x=samples['train']
    valid=[(r,v) for r,v in zip(sub,x) if v is not None]
    counts=Counter((r['label'],r['material']) for r,v in valid)
    strata=Counter(k[0] for k in counts)
    weights=np.array([1/(2*strata[r['label']]*counts[r['label'],r['material']]) for r,_ in valid])
    model=fit(np.stack([v for _,v in valid]),np.array([r['label'] for r,_ in valid]),weights)
    def scores(s):
        return np.array([np.nan if v is None else float(score(model,v)) for v in samples[s][1]])
    sub,_=samples['calibration']; p=scores('calibration')
    y=np.array([r['label'] for r in sub]); fam=np.array([r['family'] for r in sub])
    def eligible(t):
        acc=p>=t
        return np.mean(acc[y==0])<=.02 and all(np.mean(acc[(y==0)&(fam==f)])<=.05 for f in set(fam[y==0]))
    high=next((t for t in np.arange(.60,1.0,.005) if eligible(t)),1.0)
    low=next((t for t in np.arange(.40,0,-.005) if np.mean(p[y==1]<=t)<=.02),0.)
    model.update(accept=round(float(high),5),reject=round(float(low),5))
    report=dict(dataset_sha256=hashlib.sha256(source).hexdigest(),thresholds=[model['reject'],model['accept']],splits={})
    for s,(group,_) in samples.items():
        p=scores(s)
        summary=metrics(group,p,model['reject'],model['accept'])
        for k in ('light','family'):
            summary[k]={}
            for tag in sorted({r[k] for r in group}):
                sel=np.array([r[k]==tag for r in group])
                summary[k][tag]=metrics([r for r in group if r[k]==tag],p[sel],model['reject'],model['accept'])
        summary.update(houses=len({r['house'] for r in group}),materials=len({r['material'] for r in group}))
        report['splits'][s]=summary
    weights_file=HERE/'color_head.json'
    with weights_file.open('x') as f:json.dump(model,f)
    report['weight_sha256']=hashlib.sha256(weights_file.read_bytes()).hexdigest()
    (HERE/'training_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:{key:v for key,v in g.items() if key not in ('light','family')} for k,g in report['splits'].items()})


if __name__=='__main__':main()
