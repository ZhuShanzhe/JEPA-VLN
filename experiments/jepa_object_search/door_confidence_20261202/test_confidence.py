"""Calibrate on synthetic validation rooms and audit frozen held-out sequences."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SPATIAL=ROOT/'door_spatial_jepa_20261202'
sys.path.insert(0,str(SPATIAL))
from spatial_head import Encoder, encode, raster_inputs, load_head
from train_spatial import build_pairs, disturb, predict
from confirmation import METHODS, MAX_TRACK_GAP_M, MIN_YAW_RAD, MIN_MOVE_M


MAX_GAP=1.25
MIN_SCORE_MARGIN=.05


def view_changed(a,b):
    angle=abs(math.remainder(float(a[3]-b[3]),2*math.pi))
    return bool(angle>=MIN_YAW_RAD or (a[:3]-b[:3]).norm()>=MIN_MOVE_M)


def measured(geometry):
    return torch.isfinite(geometry[4:8]).all()


def map_gap(a,b):
    return float((a[4:7]-b[4:7]).norm()) if measured(a) and measured(b) else math.inf


def group_trials(meta, initial, clean):
    """Replay the same candidate hypothesis for each positive and negative trial."""
    by_identity=defaultdict(list)
    for i,r in enumerate(meta):
        by_identity[(r.get('house'),r.get('split'),r['instance'])].append(i)
    fixed=set()
    trials=[]
    for i,j,label in initial:
        i,j,label=int(i),int(j),int(label)
        if (i,j) in fixed:
            continue
        fixed.add((i,j))
        pj=meta[j]
        candidates=by_identity[(pj.get('house'),pj.get('split'),pj['instance'])]
        # No scores are seen by the view schedule, fixed across all policies.
        # For recorded scenes, only use frames later than the first candidate.
        if 'step' in pj:
            options=sorted((k for k in candidates if meta[k]['step']>pj['step']),
                           key=lambda k:meta[k]['step'])
        else:
            gen=np.random.default_rng(i*14357+j)
            options=gen.permutation(candidates)
        accepted=[j]
        for k in options:
            if k==i or any(not view_changed(clean[k],clean[v]) for v in accepted+[i]):
                continue
            accepted.append(int(k))
            if len(accepted)==4:
                break
        trials.append((i,accepted,label))
    return trials


def matrix(head,loc,ctx,geom,trials,selected_boxes=None):
    keys=sorted({(i,j) for i,chain,_ in trials for d in chain
                 for j in (d if isinstance(d,list) else [d])})
    outputs=predict(head,np.array([[i,j,0] for i,j in keys],np.int64),loc,ctx,geom.to(loc.device))
    score=dict(zip(keys,outputs))
    table=np.full((len(trials),4),np.nan)
    labels=np.zeros(len(trials),bool)
    # A fresh pose with no usable candidate still consumes one acquired view.
    lengths=np.zeros(len(trials),int)
    for line,(i,chain,label) in enumerate(trials):
        lengths[line]=len(chain)
        labels[line]=label
        for k,choice in enumerate(chain):
            if isinstance(choice,list):
                options=sorted(((score[i,j],j) for j in choice),reverse=True)
                if len(options)>1 and options[0][0]-options[1][0]<MIN_SCORE_MARGIN:
                    continue
                _,j=options[0]
            else:
                j=choice
            if map_gap(geom[i],geom[j])<=MAX_GAP and (k==0 or map_gap(geom[chain[0]],geom[j])<=MAX_TRACK_GAP_M):
                table[line,k]=score[i,j]
                if selected_boxes is not None:
                    selected_boxes[line,k]=j
    return table,labels,lengths


def prefixes(table):
    result={key:[] for key in METHODS}
    new=np.where(np.isfinite(table),table,-np.inf)
    for k in range(2,5):
        view=new[:,:k]
        top=np.sort(view,axis=1)[:,-2:]
        mean=np.divide(np.where(np.isfinite(view),view,0).sum(1),np.maximum(np.isfinite(view).sum(1),1))
        for key,values in (('max',top[:,1]),('fresh_max',new[:,1:k].max(1)),('mean',mean),
                           ('top2_mean',top.mean(1)),('min2',top[:,0])):
            result[key].append(values)
    return {key:np.stack(values,axis=1) for key,values in result.items()}


def summarize(labels,accepted,views,direct=None,medium=None,opened=None):
    tp=int(np.count_nonzero(accepted&labels))
    fp=int(np.count_nonzero(accepted&~labels))
    pos=int(labels.sum())
    neg=int((~labels).sum())
    stats=dict(trials=len(labels),positive=pos,negative=neg,tp=tp,fp=fp,
               recall=tp/max(1,pos),fpr=fp/max(1,neg),extra_views=int(views.sum()),views_per_trial=float(views.mean()))
    if direct is not None:
        stats.update(direct=int(direct.sum()),medium=int(medium.sum()),confirmed_after_review=int((accepted&~direct).sum()),
                     mean_views_per_moderate=float(views[medium].mean()) if medium.any() else 0.,
                     low_or_invalid=int((~(direct|medium)).sum()))
    if opened is not None:
        stats['direct_false_matches']=int((direct&~labels).sum())
    return stats


def outcomes(table,lengths,aggregate,low,high,confirm,budget):
    initial=table[:,0]
    direct=initial>=high
    medium=(initial>=low)&~direct
    passed=(table[:,1:1+budget]>=low)&(aggregate[:,:budget]>=confirm)&medium[:,None]
    found=passed.any(1)
    waits=np.where(found,passed.argmax(1)+1,np.minimum(budget,lengths-1))
    return direct,medium,found,waits*medium


def verdict(table,labels,lengths,aggregate,low,high,confirm,budget):
    direct,medium,found,views=outcomes(table,lengths,aggregate,low,high,confirm,budget)
    return summarize(labels,direct|found,views,direct,medium,True)


def calibrate(table,labels,lengths):
    initial=table[:,0]
    neg=initial[~labels&np.isfinite(initial)]
    possible=np.unique(np.r_[initial[np.isfinite(initial)],1.])
    high=next(float(t) for t in possible if np.count_nonzero(neg>=t)/max(1,(~labels).sum())<=.01)
    calibrations={}
    scores=prefixes(table)
    for method in METHODS:
        candidates=[]
        # Same search grid and error budget for all fusion variants.
        for low in np.arange(.30, min(.91,high),.05):
            for confirm in np.arange(.50,1.,.0125):
                for budget in (1,2,3):
                    v=verdict(table,labels,lengths,scores[method],low,high,confirm,budget)
                    if v['fpr']<=.05:
                        priority=(v['tp'],-v['fp'],-v['extra_views'],-budget,confirm,low)
                        candidates.append((priority,dict(method=method,low=float(low),high=high,
                                                 confirm=float(confirm),max_reviews=budget),v))
        if not candidates:
            raise RuntimeError('no policy reached validation false-match budget')
        order,config,stats=max(candidates,key=lambda x:x[0])
        calibrations[method]=(config,stats,list(order[:4]))
    selected=max(METHODS,key=lambda key:calibrations[key][2])
    # If validation differs by at most one incorrect match at equal recall and cost,
    # prefer the mean so an isolated high score cannot dominate conflicting evidence.
    winner,mean=calibrations[selected][1],calibrations['mean'][1]
    if mean['tp']==winner['tp'] and mean['fp']<=winner['fp']+1 and (
            mean['extra_views']<=winner['extra_views']+math.ceil(.01*len(labels))):
        selected='mean'
    return selected,calibrations


def assess(table,labels,lengths,policies,single):
    results={}
    aggs=prefixes(table)
    for method,(cfg,_,_) in policies.items():
        args=[cfg[k] for k in ('low','high','confirm','max_reviews')]
        results[method]=verdict(table,labels,lengths,aggs[method],*args)
    results['single_view']=summarize(labels,table[:,0]>=single,np.zeros(len(table),int))
    return results


def changes(table,labels,lengths,cfg,single):
    a,_,b,_=outcomes(table,lengths,prefixes(table)[cfg['method']],
                     *(cfg[k] for k in ('low','high','confirm','max_reviews')))
    accepted=a|b
    baseline=table[:,0]>=single
    lost=baseline&~accepted&labels
    return dict(recovered_true=int((accepted&~baseline&labels).sum()),lost_true=int(lost.sum()),
                lost_without_further_view=int((lost&(lengths==1)).sum()),
                new_false=int((accepted&~baseline&~labels).sum()),
                removed_false=int((baseline&~accepted&~labels).sum()))


def open_replay(device):
    packet=np.load(SPATIAL/'private_rgbd_panel.npz')
    all_meta=json.loads(str(packet['meta']))
    # Keep the explicit legacy pair as a named audit and avoid duplicate rows in the main panel.
    keep=[i for i,r in enumerate(all_meta) if r['tag']=='complete' or r['tag'].startswith(('first_','second_'))]
    meta=[dict(all_meta[i],instance=all_meta[i]['identity']) for i in keep]
    geo=torch.from_numpy(packet['geometry'][keep])
    encoder=Encoder(ROOT).eval().to(device)
    inputs=[raster_inputs(packet[f'rgb_{i}'].tobytes(),all_meta[i]['box']) for i in keep]
    loc,ctx=encode(encoder,inputs)
    initial=np.array([(i,j,int(p['instance']==q['instance'])) for i,p in enumerate(meta) for j,q in enumerate(meta)
                      if p['tag']==q['tag']=='complete' and p['step']<q['step']
                      and view_changed(geo[i],geo[j])])
    return meta,geo,loc,ctx,initial


def recorded_trials(meta,initial,geometry):
    """Use later recorded views and all their competing boxes, without identity linkage."""
    by_step=defaultdict(list)
    for i,row in enumerate(meta):
        if row['tag']=='complete':
            by_step[row['step']].append(i)
    trials=[]
    for i,j,label in initial:
        chain=[int(j)]
        poses=[geometry[i],geometry[j]]
        for step,choices in sorted(by_step.items()):
            pose=geometry[choices[0]]
            if step<=meta[j]['step'] or any(not view_changed(pose,p) for p in poses):
                continue
            chain.append(choices)
            poses.append(pose)
            if len(chain)==4:
                break
        trials.append((int(i),chain,int(label)))
    return trials


def check_handoff(meta,trials,mat,boxes,cfg):
    t,_,lengths=mat
    low,high,c,budget=(cfg[k] for k in ('low','high','confirm','max_reviews'))
    direct,_,found,views=outcomes(t,lengths,prefixes(t)[cfg['method']],low,high,c,budget)
    correct=wrong=0
    for i in np.flatnonzero(direct|found):
        selected=boxes[i,views[i]]
        if selected<0:
            raise RuntimeError('accepted without a candidate')
        if meta[trials[i][0]]['instance']==meta[selected]['instance']:
            correct+=1
        else:
            wrong+=1
    return dict(handoff_same_instance=correct,handoff_wrong_instance=wrong)


def run_fresh(device,head,single):
    """New rooms used after policy selection to verify the chosen rule."""
    import train_spatial
    saved=json.loads((HERE/'threshold_results.json').read_text())
    policies={key:(value,None,None) for key,value in saved['policies'].items()}
    train_spatial.SPLITS={'fresh':range(76,100)}
    meta,clean,loc,ctx=train_spatial.collect(device,True)
    trials=group_trials(meta,build_pairs(meta,'fresh'),clean)
    cases={}
    paired={}
    for kind,seed in (('nominal',2561),('stress',9437)):
        estimated=disturb(clean,np.random.default_rng(seed),stress=kind=='stress')
        mat=matrix(head,loc.to(device),ctx.to(device),estimated,trials)
        cases[kind]=assess(*mat,policies,single)
        paired[kind]=changes(*mat,policies[saved['selected']][0],single)
    report=dict(rooms=24,selected=saved['selected'],data=cases,paired=paired)
    (HERE/'fresh_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--skip-replay',action='store_true')
    cli.add_argument('--fresh',action='store_true')
    args=cli.parse_args()
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    head,single=load_head(SPATIAL/'bounded_shared.pt',device)
    if args.fresh:
        return run_fresh(device,head,single)
    # Read the local feature cache created by train_spatial.py in the previous run.
    cache=SPATIAL/'synthetic_spatial_features_shared.pt'
    meta,clean,loc,ctx=torch.load(cache,weights_only=False,map_location='cpu')
    loc,ctx=loc.to(device),ctx.to(device)
    results={}
    for split,seed in (('val',30736),('test',94661)):
        initial=build_pairs(meta,split)
        noisy=disturb(clean,np.random.default_rng(seed),stress=False)
        trials=group_trials(meta,initial,clean)
        dataset=matrix(head,loc,ctx,noisy,trials)
        if split=='val':
            selection,configs=calibrate(*dataset)
        results[split]=assess(*dataset,configs,single)
        if split=='test':
            stress=disturb(clean,np.random.default_rng(6912),stress=True)
            results['test_stress']=assess(*matrix(head,loc,ctx,stress,trials),configs,single)
    report=dict(selected=selection,policies={k:v[0] for k,v in configs.items()},data=results,
                baselines=dict(single_view_threshold=single,target_validation_fpr=.05,direct_high_target_fpr=.01))
    (HERE/'thresholds.json').write_text(json.dumps(configs[selection][0],indent=2)+'\n')
    if not args.skip_replay:
        meta,geo,loc,ctx,initial=open_replay(device)
        panel=recorded_trials(meta,initial,geo)
        selected_boxes=np.full((len(panel),4),-1,int)
        pm=matrix(head,loc,ctx,geo,panel,selected_boxes)
        report['replay']=assess(*pm,configs,single)
        report['replay_handoff']=check_handoff(meta,panel,pm,selected_boxes,configs[selection][0])
        report['replay_delta']=changes(*pm,configs[selection][0],single)
        keys={row['tag']:i for i,row in enumerate(meta)}
        for key in ('second_native','second_full'):
            i,j=keys['first_native'],keys[key]
            trial=recorded_trials(meta,[(i,j,1)],geo)
            selected_boxes=np.full((1,4),-1,int)
            named=matrix(head,loc,ctx,geo,trial,selected_boxes)
            scores,labels,lengths=named
            values=[None if not np.isfinite(x) else float(x) for x in scores[0,:lengths[0]]]
            result=assess(scores,labels,lengths,configs,single)[selection]
            credited=check_handoff(meta,trial,named,selected_boxes,configs[selection][0])
            report.setdefault('named_white_door',{})[key]=dict(scores=values,accepted=result['tp']==1,
                                                               extra_views=result['extra_views'],**credited)
    (HERE/'threshold_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
