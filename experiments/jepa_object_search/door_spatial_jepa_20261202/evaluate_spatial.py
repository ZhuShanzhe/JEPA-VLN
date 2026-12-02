"""Audit predictions on frozen replay inputs, keeping raw scene data private."""
import json
from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch

from spatial_head import Encoder, ViewHead, encode, load_head, raster_inputs
from train_spatial import describe, legacy, predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def shifted_geometry(geom, first, second, gap):
    """Apply the previously logged map error as a directional sensitivity check."""
    start=geom[first,4:7]
    current=geom[second,4:7]
    directions=[current-start,*torch.eye(3),*list(-torch.eye(3))]
    for offset in directions:
        if not torch.isfinite(offset).all() or offset.norm()<1e-6:
            continue
        revised=geom.clone()
        revised[second,4:7]=start+gap*offset/offset.norm()
        yield revised


def panel_pairs(meta,kind):
    data=[(i,j,int(meta[i]['identity']==meta[j]['identity'])) for i in range(len(meta)) for j in range(i+1,len(meta))
           if meta[i]['tag']==meta[j]['tag']==kind and meta[i]['step']!=meta[j]['step']]
    return np.array(data,dtype=np.int64).reshape(-1,3)


def main():
    torch.set_num_threads(4)
    data=np.load(HERE/'private_rgbd_panel.npz')
    meta=json.loads(str(data['meta']))
    geometry=torch.from_numpy(data['geometry'])
    index={r['tag']:i for i,r in enumerate(meta) if r['tag'].startswith(('first_','second_'))}
    cases={'actual_small_second':('first_native','second_native'),
           'complete_second':('first_native','second_full'),'both_complete':('first_full','second_full')}
    panels={tag:panel_pairs(meta,tag) for tag in ('native','complete')}
    encoder=Encoder(ROOT).eval()
    inputs=[raster_inputs(data[f'rgb_{i}'].tobytes(),r['box']) for i,r in enumerate(meta)]
    fe,ce=[],[]
    for i in range(0,len(inputs),18):
        l,c=encode(encoder,inputs[i:i+18])
        fe.append(l)
        ce.append(c)
    loc,ctx=torch.cat(fe),torch.cat(ce)
    report=dict(protocol='HM3D same-room replay, measured sensor depth and simulator camera pose',
                record_types=dict(Counter(r['tag'] for r in meta)),
                distinct_doors=len(set(r['identity'] for r in meta)),
                views=len(set(r['step'] for r in meta)),panels={},pairs={})
    no_depth=geometry.clone()
    no_depth[:,4:8]=float('nan')
    for name in ('original','previous','joint','image','geometry','geometry_shared','bounded_shared'):
        if name in ('original','previous'):
            path=ROOT/('door_training_20261202/door_jepa.pt' if name=='previous' else 'jepa_reid_v20/model/jepa.pt')
            pack=torch.load(path,map_location='cpu',weights_only=True)
            head=ViewHead().eval()
            head.load_state_dict(pack['state_dict'])
            threshold=float(pack['threshold'])
            score=lambda pairs,geom: legacy(head,pairs,loc,geom)
        else:
            head,threshold=load_head(HERE/f'{name}.pt')
            score=lambda pairs,geom: predict(head,pairs,loc,ctx,geom)
        for key,(a,b) in cases.items():
            i,j=index[a],index[b]
            point_delta=geometry[j,4:7]-geometry[i,4:7]
            gap=point_delta.norm().item() if torch.isfinite(point_delta).all() else None
            arr=np.array([[i,j,1]],dtype=np.int64)
            row=report['pairs'].setdefault(key,dict(
                depth_center_gap_m=gap,box_target_fractions=[meta[i]['purity'],meta[j]['purity']],
                delta_degrees=math.degrees(float(geometry[i,3]-geometry[j,3]))))
            value=float(score(arr,geometry)[0])
            shifted=[float(score(arr,altered)[0]) for altered in shifted_geometry(geometry,i,j,.512)]
            row[name]=dict(score=value,threshold=threshold,accepts=value>=threshold,
                           no_depth_score=float(score(arr,no_depth)[0]),
                           shifted_map_0512_range=[min(shifted),max(shifted)] if shifted else None,
                           shifted_map_0512_pass=sum(score_value>=threshold for score_value in shifted),
                           shifted_map_0512_count=len(shifted))
        for kind,entries in panels.items():
            if len(entries):
                scores=score(entries,geometry)
                metrics=describe(entries[:,2],scores,threshold)
                if name=='bounded_shared':
                    metrics['false_match_geometry_gaps_m']=[
                        float((geometry[i,4:7]-geometry[j,4:7]).norm())
                        for (i,j,same),value in zip(entries,scores)
                        if not same and value>=threshold and torch.isfinite(geometry[[i,j],4:7]).all()]
                report['panels'].setdefault(kind,{})[name]=metrics
    # Compare false matches to other doors from the same reference frame.
    target=index['first_native']
    positive=index['second_full']
    other=[i for i,r in enumerate(meta) if r['tag']=='complete' and r['identity']!=meta[target]['identity']]
    if other:
        network,threshold=load_head(HERE/'bounded_shared.pt')
        combos=np.asarray([(target,positive,1),*((target,j,0) for j in other)],np.int64)
        scores=predict(network,combos,loc,ctx,geometry)
        report['reference_competitors']=dict(different_door_crops=len(other),max_negative_score=float(scores[1:].max()),
            false_matches=int((scores[1:]>=threshold).sum()),positive_rank=int((scores[1:]>=scores[0]).sum())+1)
    (HERE/'replay_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
