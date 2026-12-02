"""Precompute new future locations for possible source proposals, without target images."""
import json
import sys

import numpy as np
from PIL import Image
import torch
from cross_category import ROOT,HERE,DATA,RAW,rows
from prediction import ViewLocationPredictor


def main():
    sys.path[:0]=[str(ROOT/'jepa_reid_v20/model'),str(ROOT/'jepa_reid_v21/model')]
    from reid_model import Encoder,preprocess,mask_context
    from encode_proposals import support,evidence_image
    torch.set_num_threads(3)
    encoder=Encoder(ROOT).base.eval()
    model=ViewLocationPredictor()
    frames={r['frame_id']:{k:r[k] for k in ('rgb','K','T_world_from_camera','depth')} for r in rows(DATA/'frames.jsonl')}
    old=json.loads((RAW/'known_choices.json').read_bytes())
    table={}
    for i,g in zip((0,2),old):
        p=RAW/'independent'
        meta=json.loads((p/f'{i}.json').read_bytes())
        masks=np.load(p/f'{i}.npz')
        names={f"id{r['mask_id']}" for r in meta['answers']['original']['objects'] if r['mask_id'] is not None}
        names.update(x for x in meta['seeds'].values() if x is not None)
        options={'detector':g['detector']}
        for name in names:
            y,x=np.where(masks[name])
            options[name]=(np.array([x.min(),y.min(),x.max()+1,y.max()+1])/518).tolist()
        src,dst=frames[g['src']],frames[g['dst']]
        img=np.asarray(Image.open(DATA/src['rgb']).convert('RGB'))
        K=np.array(src['K']);T=np.array(src['T_world_from_camera']);D=np.array(dst['T_world_from_camera'])
        d=np.load(DATA/src['depth'])
        table[g['category']]={}
        for name,bb in options.items():
            box=np.asarray(bb); reg=box*384
            P=support(d,reg,K,T)
            if P is None:continue
            crop,_=evidence_image(img,reg,mask_context,preprocess)
            with torch.inference_mode():z=encoder.forward_features(crop[None])['x_norm_clstoken'][0]
            def v(M):return (M[:3,:3].T@(P-M[:3,3]))*[1,-1,1]
            yaw=lambda M:np.arctan2(M[2,2],M[0,2])
            out=model.predict_batch(z,box,v(T),v(D)[None],yaw(D)-yaw(T),np.diag(K)[:2]/384)
            table[g['category']][name]=dict(source_box=box.tolist(),forecast=out['boxes'][0].tolist(),
                                            valid=bool(out['valid'][0]))
    (RAW/'independent/forecast_lookup.json').write_text(json.dumps(table))


if __name__=='__main__':main()
