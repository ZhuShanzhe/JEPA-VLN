"""Estimate broad white/off-white material color from source RGB and its bound instance mask."""
from functools import lru_cache
import json
from pathlib import Path
import cv2
import numpy as np


MODEL_FILE=Path(__file__).resolve().with_name('color_head.json')
FEATURE_VERSION='rgb-mask-context-lab-v1'


def _quant(values, q):
    return np.quantile(values,q,axis=0).ravel()


def color_features(raw,mask):
    if isinstance(raw,(bytes,bytearray,memoryview)):
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None: return None,'source_decode'
        rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    else:
        rgb=np.asarray(raw)
    mask=np.asarray(mask)
    if (rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8 or mask.ndim!=2 or
        mask.shape!=rgb.shape[:2]):
        return None,'unaligned_source'
    m=mask.astype(bool)
    if m.sum()<80 or (~m).sum()<100:
        return None,'insufficient_selected_or_context_pixels'
    y,x=np.where(m)
    if min(np.ptp(y),np.ptp(x))<5:
        return None,'thin_selection'
    # Work at comparable sampling density for training renders and native SAM inputs.
    inner=cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    if inner.sum()<.55*m.sum():inner=m
    slack=max(10,int(.6*max(np.ptp(x),np.ptp(y))))
    region=np.zeros(m.shape,bool)
    region[max(0,y.min()-slack):min(len(m),y.max()+slack+1),
           max(0,x.min()-slack):min(m.shape[1],x.max()+slack+1)]=True
    surround=region & ~cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    if surround.sum()<100: surround=~m
    lab=cv2.cvtColor(rgb.astype(np.float32)/255.,cv2.COLOR_RGB2LAB)
    fg=lab[inner]; bg=lab[surround]; whole=lab[~m]
    fg=fg[::max(1,len(fg)//1400)]; bg=bg[::max(1,len(bg)//2400)]
    whole=whole[::max(1,len(whole)//3000)]
    if np.percentile(fg[:,0],75)<12: return None,'underexposed'
    if (rgb[inner].min(1)>249).mean()>.85:return None,'clipped_surface'
    lights=np.quantile(fg[:,0],[.25,.5,.75,.90])
    raw_chroma=np.linalg.norm(fg[:,1:],axis=1)
    feats=[lights,_quant(fg[:,1:],[.25,.5,.75]),_quant(raw_chroma,[.25,.5,.8])]
    for ref in (bg,whole):
        # A bright, relatively neutral area is a *possible* illuminant reference; the
        # classifier also sees absolute surface color and reference strength.
        bright=ref[ref[:,0]>=np.quantile(ref[:,0],.55)]
        c=np.linalg.norm(bright[:,1:],axis=1)
        neutral=bright[c<=np.quantile(c,.35)]
        anchor=np.median(neutral,axis=0)
        ab=fg[:,1:]-anchor[1:]
        feats.extend(([lights[1]-anchor[0], lights[1]/max(15.,anchor[0])],
                      anchor[1:],_quant(ab,.5),_quant(np.linalg.norm(ab,axis=1),[.5,.8])))
    return np.concatenate(feats).astype(np.float64),'ok'


def score(model, features):
    x=(np.asarray(features)-np.asarray(model['center']))/np.asarray(model['scale'])
    h=np.tanh(np.clip(x,-6,6)@np.asarray(model['w1'])+np.asarray(model['b1']))
    logits=h@np.asarray(model['w2'])+model['b2']
    return 1/(1+np.exp(-np.clip(logits,-35,35)))


@lru_cache(maxsize=1)
def _load():
    model=json.loads(MODEL_FILE.read_bytes())
    if model['features']!=FEATURE_VERSION:raise ValueError('color feature version mismatch')
    return model


def adjudicate_color(raw, mask, measurement, requested_family='broad_light_neutral'):
    if requested_family!='broad_light_neutral':
        return dict(decision='abstain',reason='unsupported_requested_color',probability=None)
    if not isinstance(measurement,dict) or not measurement.get('mask_valid'):
        return dict(decision='abstain',reason='unverified_selection',probability=None)
    feat,reason=color_features(raw,mask)
    if feat is None:return dict(decision='abstain',reason=reason,probability=None)
    model=_load()
    p=float(score(model,feat))
    decision='accept' if p>=model['accept'] else 'reject' if p<=model['reject'] else 'abstain'
    return dict(decision=decision,probability=round(p,6),reason='trained_material_color',
                accept_at=model['accept'],reject_at=model['reject'])
