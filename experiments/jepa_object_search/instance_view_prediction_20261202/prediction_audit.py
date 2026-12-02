"""Fixed checkpoint audit with the house as the resampling unit."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from prediction import ViewLocationPredictor
from train_prediction import HERE,ROOT,SEED,build,digest,fit,overlap,read


def audit_crops():
    def padding(box):
        x,y,r,b=box
        dx=(r-x)*.15
        dy=(b-y)*.15
        return [max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),
                min(384,math.ceil(r+dx)),min(384,math.ceil(b+dy))]
    obs=read(ROOT/'jepa_reid_v20/data/manifest.jsonl')
    assert all(r['tight_bbox']==padding(r['bbox']) for r in obs)
    # Test the real detector crop function with a known coordinate image.
    import sys
    sys.path.insert(0,str(ROOT/'jepa_reid_v21/model'))
    from encode_proposals import evidence_image
    rgb=np.arange(384*384*3,dtype=np.int32).reshape(384,384,3)
    boxes=read(ROOT/'jepa_reid_v21/detector/predictions.jsonl')
    cnt=0
    for row in boxes:
        for proposal in row['boxes']:
            bb=proposal['xyxy']
            actual,_=evidence_image(rgb,bb,lambda image,region:image,lambda image:image)
            l,t,r,b=padding(bb)
            assert np.array_equal(actual,rgb[t:b,l:r])
            cnt+=1
    return {'crop_margin_each_side':.15,'manifest_source_crop_bounds_verified':len(obs),
            'detector_crop_function_matches_margin':cnt,
            'representation':'First 768 dims of frozen DINOv2 ViT-B/14 region CLS, L2 normalized then fixed projection.'}


def summarize_joint_delta(difference,house_labels,rng_seed):
    houses=np.unique(house_labels)
    per=np.array([np.mean(difference[house_labels==h]) for h in houses],dtype=float)
    rng=np.random.default_rng(rng_seed)
    means=per[rng.integers(len(per),size=(10000,len(per)))].mean(1)
    return dict(houses_positive=int((per>1e-8).sum()),houses_tied=int((np.abs(per)<=1e-8).sum()),
                houses_negative=int((per< -1e-8).sum()),house_macro_mean=round(float(per.mean()),5),
                house_macro_bootstrap_95=np.quantile(means,[.025,.975]).round(5).tolist(),
                pooled_pair_mean=round(float(difference.mean()),5),
                per_house={h:round(float(x),5) for h,x in zip(houses,per)})


def run():
    torch.set_num_threads(3)
    official=json.loads((HERE/'prediction_results.json').read_bytes())
    checkpoint=HERE/'view_location.pt'
    assert digest(checkpoint)==official['weights_sha256']
    engine=ViewLocationPredictor(checkpoint)
    data,raw=build()
    d=data['test']
    direct,ep=fit(data,raw,0)
    assert ep==official['epochs_selected_using_validation']['direct']
    with torch.no_grad():
        a,b,box,src,dst,yaw,f,goal=d[:8]
        z=engine.net.embed(raw)
        jp,jz,pp=engine.net(z[a],box,src,dst,yaw,f)
        dp,_,_=direct(z[a],box,src,dst,yaw,f)
        pred={k:p.clamp(0,1) for k,p in [('joint',jp),('direct_same_arch',dp),('depth_projection',pp)]}
        m={}
        for name,p in pred.items():
            i=overlap(p,goal)
            center=(((p[:,:2]+p[:,2:])-(goal[:,:2]+goal[:,2:]))/2).norm(dim=1)
            m[name]={'iou':i.numpy(),'iou_at_least_half':(i>=.5).float().numpy(),'center_error':center.numpy()}
            assert abs(i.mean().item()-official['test']['overall']['methods'][name]['mean_iou'])<.00006
        # Smoke the public numpy API on true held-out inputs, multiple poses for one source.
        ids=np.flatnonzero(a.numpy()==int(a[0]))
        r=engine.predict_batch(raw[a[0]].numpy(),box[0].numpy(),src[0].numpy(),dst[ids].numpy(),
                               yaw[ids].numpy(),f[0].numpy())
        assert np.allclose(r['boxes'],pred['joint'][ids].numpy(),atol=1e-5)
        bad=engine.predict_batch(raw[a[0]].numpy(),box[0].numpy(),src[0].numpy(),[[0,0,-1],[0,np.nan,1]],
                                 [0.,0.],f[0].numpy())
        assert not bad['valid'].any()
    groups={}
    for cohort,s in [('overall',np.ones(len(a),dtype=bool)),('instance_crops',d[8]=='instance_crops'),
                     ('actual_proposals',d[8]=='actual_proposals')]:
        groups[cohort]={}
        for other in ['direct_same_arch','depth_projection']:
            groups[cohort][other]={}
            for key in m['joint']:
                sign=-1 if key=='center_error' else 1
                dif=sign*(m['joint'][key][s]-m[other][key][s])
                groups[cohort][other][key]=summarize_joint_delta(dif,d[9][s],SEED+19)
    cats={k:sorted(set(v[10])) for k,v in data.items()}
    assert all('door' not in word for words in cats.values() for word in words)
    report=dict(weights_sha256=digest(checkpoint),input_audit=audit_crops(),category_names=cats,
         inference_batch_smoke=dict(true_inputs=len(ids),invalid_inputs_rejected=len(bad['valid'])),
         metric_conventions='Positive favors the joint head. Macro: equal house weights. Percentile 95% CI resamples 16 whole houses in pairs, 10,000 draws, seed 50641. Center gains are comparator error minus joint error in image-side units.',
         paired=groups)
    (HERE/'prediction_house_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    for k,g in groups.items():
        for name,rows in g.items():
            v=rows['iou']
            print(k,name,v['house_macro_mean'],v['house_macro_bootstrap_95'],v['houses_positive'],flush=True)


if __name__=='__main__':
    run()
