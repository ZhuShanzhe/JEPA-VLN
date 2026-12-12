"""Summarize only matched starts. Never read or return poses, images or trajectories."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())

def by_house(groups):
    r=[p for h in groups for p in h]
    arms=('old','parent','new')
    counts=dict(houses=len(groups),starts=len(r),objects=sum(len(set(p['oid'] for p in h))for h in groups),
                classes=len(set(p['category'] for p in r)))
    def take(u):return [sum(p[k]['eligible']for p in u)for k in arms]
    counts.update(eligible=take(r),moves=[sum(p[k]['moves']for p in r)for k in arms],
                  reached=[sum(p[k]['reached']for p in r)for k in arms],outcomes=Counter(p['new']['reason']for p in r))
    counts['bands']=[]
    for band in (0,1):
        u=[p for p in r if p['band']==band]
        counts['bands'].append(dict(starts=len(u),eligible=take(u)))
    # Resample houses in matched pairs with equal house weight. Report the
    # average difference across houses separately from the pooled episode rate.
    gen=np.random.default_rng(61212)
    idx=gen.integers(0,len(groups),size=(20000,len(groups)))
    for k in arms[:2]:
        delta=np.array([sum(int(p['new']['eligible'])-int(p[k]['eligible']) for p in h)/len(h) for h in groups])
        wins=sum(not p[k]['eligible'] and p['new']['eligible']for p in r)
        losses=sum(p[k]['eligible']and not p['new']['eligible']for p in r)
        assert wins-losses==sum(p['new']['eligible']for p in r)-sum(p[k]['eligible']for p in r)
        changes=dict(wins=wins,losses=losses,improved_houses=int((delta>0).sum()),
                     tied_houses=int((delta==0).sum()),worse_houses=int((delta<0).sum()))
        if len(groups)>=10:changes.update(mean_house_pp=round(float(delta.mean()*100),3),
           ci95_house_pp=np.round(np.quantile(delta[idx].mean(1)*100,[.025,.975]),3).tolist())
        counts['vs_'+k]=changes
    return counts

def summary(root=HERE,tag='e'):
    controls=[]
    for i in (1,14,21,39):
        prior=read(root/f'test_approach_a_{i}'/'pairs_private.json')
        later=[json.loads(row)for row in (root/f'check_margin_{tag}_{i}'/'records_private.jsonl').read_bytes().splitlines()]
        assert len(later)==len(prior)
        house=[]
        for a,b in zip(prior,later):
            assert (a['oid'],a['index'],a['new'])==(b['oid'],b['index'],b['previous'])
            house.append(dict(a,parent=b['previous'],new=b['current']))
        controls.append(house)
    out=dict(order=['before_changes','approach_parent','conservative'],development=by_house(controls))
    extra=read(root/f'check_margin_{tag}_32'/'summary.json')
    out['fifth_house']=extra
    test=root/f'cross_scene_{tag}'
    stamps=[read(test/f'plan_{k}.json')for k in range(4)]
    assert all(s['homes']==stamps[0]['homes'] and s['sha']==stamps[0]['sha'] for s in stamps)
    assert len(set(stamps[0]['homes']))==31
    allgroups=[]
    for i in range(31):
        d=test/f'house_{i:02d}'
        frozen=read(d/'cases_private.json')
        h=[read(d/f'paired_{j:02d}_private.json')for j in range(len(frozen))]
        assert all(a['oid']==b['oid'] and a['band']==b['band'] for a,b in zip(frozen,h))
        assert read(d/'done.json')['cases']==len(h)>0
        allgroups.append(h)
    out['transfer']=by_house(allgroups)
    # The original diagnostic stopped immediately on <10 cm displacement.
    # Report its unmodified numbers first. Score the *same last camera read*
    # for every arm separately, without issuing another motion.
    checked=set()
    for v in read(root/f'low_motion_{tag}_private.json'):
        if v['home']<0:continue
        i,j,k=v['home'],v['pair'],v['version']
        x=allgroups[i][j][k]
        assert x['reason']=='blocked_translation' and x['moves']==v['duration']
        assert (i,j,k) not in checked
        checked.add((i,j,k))
        if v['dist']<=.25 and v['visible_px']>0:x['reached']=True
        if v['eligible']:
            assert v['requested'] and v['gate']=='evidence_ready'
            x['eligible']=True
            x['reason']='ready_in_range'
    assert checked=={(i,j,k)for i,h in enumerate(allgroups)for j,r in enumerate(h)
                     for k in ('old','parent','new')if r[k]['bumps']}
    out['last_frame_checked']=by_house(allgroups)
    return out
if __name__=='__main__':print(json.dumps(summary(),indent=2))
