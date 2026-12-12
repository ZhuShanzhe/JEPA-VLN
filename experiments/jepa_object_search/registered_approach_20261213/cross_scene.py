"""Frozen local control transfer test. No live requests or online benchmark labels."""
import sys,os,json,inspect,hashlib
from pathlib import Path
import multi_approach as m
from compare_margin import source
from collections import Counter
import numpy as np

HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def run_scene(index,folder,manifest,ep,scene,parent):
    name=folder/f'house_{index:02d}'
    name.mkdir(mode=0o700,exist_ok=True)
    if (name/'done.json').exists():return
    threshold=.25
    goals=m.load(scene/'goals.json')['goals']
    lookup={g['object_id']:g for g in goals.values()}
    env,ds,item=m.environment(manifest,ep)
    try:
        m._reset_environment(env,item,ds)
        frozen=name/'cases_private.json'
        if not frozen.is_file():
            rows,_=m.sample(env.sim,list(goals.values()),index+700,threshold,1)
            # Keep the same near vs entry proportions as in the first diagnostic.
            # Do not replace failed starts with easier ones.
            short=[x for x in rows if x['band']==0][:8]
            edge=[x for x in rows if x['band']==1][:2]
            selected=short+edge
            with frozen.open('x')as f:json.dump(selected,f)
        selected=m.load(frozen)
        print('frozen',index,len(selected),flush=True)
        records=[]
        for i,row in enumerate(selected):
            clip=name/f'paired_{i:02}_private.json'
            if clip.exists():
                records.append(m.load(clip))
                continue
            def test(which):
                m._reset_environment(env,item,ds)
                if which is not None:m.old=which
                return m.run_one(env,row,lookup[row['oid']],threshold,which is not None)
            a=test(ORIGINAL);b=test(parent);e=test(None)
            r=dict(oid=row['oid'],category=row['category'],band=row['band'],old=a,parent=b,new=e)
            with clip.open('x')as f:json.dump(r,f)
            records.append(r)
        summary=dict(cases=len(records),objects=len({x['oid']for x in records}),
            passed=[sum(x[k]['eligible']for x in records)for k in ('old','parent','new')],
            moves=[sum(x[k]['moves']for x in records)for k in ('old','parent','new')],
            lost=[sum(x[k]['eligible']and not x['new']['eligible']for x in records)for k in ('old','parent')])
        with (name/'done.json').open('x')as f:json.dump(summary,f)
        print('finished',index,summary,flush=True)
    finally:env.close()

ORIGINAL=m.old
def main(tag,part,parts):
    os.umask(0o077)
    base=HERE.parent/'sol_registered_dispatch_b_20261212'
    current=HERE.parent/f'sol_registered_dispatch_{tag}_20261212'
    assert Path(inspect.getfile(m.InstancePriority)).resolve()==current/'instance_priority.py'
    par=source(base/'instance_priority.py','parent_ctrl')
    par.advance_before_review=source(base/'oblique_approach.py','parent_gate').advance_before_review
    _,manifest,_=m.evidence('native',m.case(14))
    cfg=m.load(Path(manifest))['manifest']['arguments']
    assert cfg['threshold']==.25
    excluded={m.case(i)['episode_id'].split('_ep')[0] for i in (1,14,21,32,39)}
    dirs=sorted(p.parent for p in Path(cfg['dataset_dir']).glob('*/goals.json') if p.parent.name not in excluded)
    assert len(dirs)==31
    folder=HERE/f'cross_scene_{tag}'
    folder.mkdir(mode=0o700,exist_ok=True)
    stamps={p.name:sha(p) for p in [Path(__file__),Path(m.__file__),current/'approach_release.json']}
    shards=folder/f'plan_{part}.json'
    plan=dict(sha=stamps,range=[part,parts,len(dirs)],homes=[hashlib.sha256(d.name.encode()).hexdigest() for d in dirs])
    if not shards.is_file():
        with shards.open('x')as f:json.dump(plan,f)
    assert m.load(shards)==plan
    for i,scene in enumerate(dirs):
        if i%parts!=part:continue
        ep=m.load(scene/'episodes.json')['episodes'][0]
        assert ep['episode_id'].split('_ep')[0]==scene.name
        run_scene(i,folder,manifest,ep,scene,par)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
