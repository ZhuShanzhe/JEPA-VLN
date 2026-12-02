"""Scan only the direct-pass threshold and confirm it on disjoint rooms."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from test_confidence import (
    SPATIAL, build_pairs, check_handoff, disturb, group_trials, load_head, matrix,
    open_replay, outcomes, prefixes, recorded_trials, summarize, verdict,
)
import train_spatial

HERE = Path(__file__).resolve().parent
DIRECT_FPR_LIMIT = .02
MAX_EXTRA_FPR = .005


def score_at(data, mean, config, high):
    return verdict(*data,mean,config['low'],high,config['confirm'],config['max_reviews'])


def single_view(data, boundary):
    scores,truth,_=data
    return summarize(truth,scores[:,0]>=boundary,np.zeros(len(truth),int))


def compare(data, config, single, thresholds):
    averages=prefixes(data[0])['mean']
    old=score_at(data,averages,config,config['high'])
    baseline=single_view(data,single)
    overall_limit=min(.05,old['fpr']+MAX_EXTRA_FPR)
    variants={}
    for h in thresholds:
        r=score_at(data,averages,config,h)
        d=r['direct_false_matches']/r['negative']
        variants[h]=dict(r,direct_fpr=d,satisfies_risk_limits=d<=DIRECT_FPR_LIMIT and r['fpr']<=overall_limit)
    return dict(previous=old,single_view=baseline,combined_fpr_limit=overall_limit,variants=variants)


def synthetic(meta,clean,loc,scene,head,split,seeds):
    trials=group_trials(meta,build_pairs(meta,split),clean)
    return {kind:matrix(head,loc,scene,disturb(clean,np.random.default_rng(seed),stress=kind=='stress'),trials)
            for kind,seed in seeds.items()}


def replay(head,device,config,single,selected):
    meta,geo,loc,ctx,initial=open_replay(device)
    cases={'complete_panel':initial}
    known={row['tag']:k for k,row in enumerate(meta)}
    for tag in ('second_full','second_native'):
        cases[tag]=[(known['first_native'],known[tag],1)]
    result={}
    for name,starts in cases.items():
        trials=recorded_trials(meta,starts,geo)
        selected_boxes=np.full((len(trials),4),-1,int)
        data=matrix(head,loc,ctx,geo,trials,selected_boxes)
        mean=prefixes(data[0])['mean']
        variants={}
        for key,hi in (('previous',config['high']),('selected',selected)):
            out=score_at(data,mean,config,hi)
            audit=check_handoff(meta,trials,data,selected_boxes,dict(config,high=hi))
            variants[key]={**out,**audit}
        result[name]=dict(variants,single_view=single_view(data,single))
        if name!='complete_panel':
            result[name]['first_score']=float(data[0][0,0])
    return result


def main():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    head,single=load_head(SPATIAL/'bounded_shared.pt',device)
    original=json.loads((HERE/'threshold_results.json').read_text())
    config=original['policies']['mean']
    # Cache generated in the preceding local experiment, containing tensors and room metadata.
    meta,clean,loc,scene=torch.load(SPATIAL/'synthetic_spatial_features_shared.pt',weights_only=False,map_location='cpu')
    loc,scene=loc.to(device),scene.to(device)
    val=synthetic(meta,clean,loc,scene,head,'val',dict(nominal=30736,stress=45108))
    grid=[i/1000 for i in range(500,int(1000*config['high'])+1)]
    sweep={kind:compare(data,config,single,grid) for kind,data in val.items()}
    allowed=[high for high in grid if all(s['variants'][high]['satisfies_risk_limits'] for s in sweep.values())]
    edge=min(allowed) if allowed else None
    # Use only passing grid points, including after rounding to a deployable increment.
    rounded=[h for h in allowed if round(1000*h)%5==0]
    selected=min(rounded,default=config['high'])
    chosen=dict(config,high=selected)
    print('Frozen on validation:',chosen,'first passing',edge,flush=True)
    tb=synthetic(meta,clean,loc,scene,head,'test',dict(nominal=94661,stress=6912))
    old_test={kind:compare(data,config,single,[selected]) for kind,data in tb.items()}
    # Do not reuse the 24 rooms assessed during the previous rule-selection experiment.
    train_spatial.SPLITS={'fresh':range(100,124)}
    meta,clean,loc,scene=train_spatial.collect(device,True)
    fresh=synthetic(meta,clean,loc.to(device),scene.to(device),head,'fresh',dict(nominal=10412,stress=13961))
    fresh_test={kind:compare(data,config,single,[selected]) for kind,data in fresh.items()}
    report=dict(previous_parameters=config,selected_parameters=chosen,lowest_passing_high=edge,
                direct_validation_fpr_limit=DIRECT_FPR_LIMIT,combined_fpr_slack=MAX_EXTRA_FPR,
                thresholds_checked=len(grid),validation=sweep,prior_holdout=old_test,
                fresh_rooms=24,fresh_holdout=fresh_test,replay=replay(head,device,config,single,selected))
    (HERE/'high_threshold_sweep.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(selected=chosen,edge=edge,fresh={k:v['variants'][selected] for k,v in fresh_test.items()},
                          replay=report['replay']),indent=2),flush=True)


def paired_intervals(data, houses, cfg, selected):
    table,labels,lengths=data
    mean=prefixes(table)['mean']
    def accepted(high):
        direct,_,review,_=outcomes(table,lengths,mean,cfg['low'],high,cfg['confirm'],cfg['max_reviews'])
        return (direct|review).astype(int)
    delta=accepted(selected)-accepted(cfg['high'])
    counts=[]
    for house in np.unique(houses):
        subset=houses==house
        pos=subset&labels
        neg=subset&~labels
        counts.append([delta[pos].sum(),pos.sum(),delta[neg].sum(),neg.sum()])
    counts=np.asarray(counts)
    rng=np.random.default_rng(61934)
    sums=counts[rng.integers(len(counts),size=(4000,len(counts)))].sum(1)
    def interval(i):
        return np.quantile(100*sums[:,i]/sums[:,i+1],[.025,.975]).tolist()
    return dict(recall_change_points=interval(0),fpr_change_points=interval(2))


def verify_margin():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    scan=json.loads((HERE/'high_threshold_sweep.json').read_text())
    cfg=scan['previous_parameters']
    initial=scan['selected_parameters']['high']
    def passes(entry,h):
        row=entry['variants'][h]
        return (row['direct_fpr']<=.015 and
                row['fpr']<=min(.05,entry['previous']['fpr']+.002))
    val=scan['validation']
    grid=val['nominal']['variants'].keys()
    allowed=[float(h) for h in grid if round(1000*float(h))%5==0 and
             all(passes(entry,h) for entry in val.values())]
    selected=min(allowed,default=cfg['high'])
    operating=dict(cfg,high=selected)
    print('Frozen before confirmation on rooms 124 through 155:',operating,flush=True)
    head,single=load_head(SPATIAL/'bounded_shared.pt',device)
    train_spatial.SPLITS={'confirmatory':range(124,156)}
    meta,clean,loc,ctx=train_spatial.collect(device,True)
    trials=group_trials(meta,build_pairs(meta,'confirmatory'),clean)
    houses=np.asarray([meta[i]['house'] for i,_,_ in trials])
    assert len(np.unique(houses))==32
    tested={}
    for kind,seed in [('nominal',21918),('stress',60911)]:
        geo=disturb(clean,np.random.default_rng(seed),stress=kind=='stress')
        data=matrix(head,loc.to(device),ctx.to(device),geo,trials)
        compared=compare(data,cfg,single,[initial,selected])
        tested[kind]=dict(previous=compared['previous'],initial=compared['variants'][initial],
                          selected=compared['variants'][selected],paired_interval=paired_intervals(data,houses,cfg,selected))
    first_holdout={k:dict(previous=e['previous'],initial=e['variants'][str(initial)])
                   for k,e in scan['fresh_holdout'].items()}
    excerpts={k:{str(h):entry['variants'][str(h)] for h in sorted({.75,initial,.85,.90,selected,.95})}
              for k,entry in val.items()}
    report=dict(previous=cfg,initial=scan['selected_parameters'],selected=operating,
                thresholds_checked=scan['thresholds_checked'],direct_calibration_limit=.015,
                total_fpr_calibration_slack=.002,room_count=32,
                first_holdout_room_count=scan['fresh_rooms'],first_holdout=first_holdout,
                validation_examples=excerpts,confirmation=tested,hm3d=replay(head,device,cfg,single,selected))
    (HERE/'high_threshold_results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-margin',action='store_true',help='Confirm the more conservative threshold on 32 further rooms.')
    if parser.parse_args().verify_margin:
        verify_margin()
    else:
        main()
