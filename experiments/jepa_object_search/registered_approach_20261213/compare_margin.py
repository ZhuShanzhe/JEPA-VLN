"""Paired replay against the direct parent with identical registered targets."""
import sys,os,json,inspect,hashlib,importlib.util
from pathlib import Path
import multi_approach as bench
from collections import Counter

HERE=Path(__file__).resolve().parent

def source(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def run(n,tag,holdout=False):
    os.umask(0o077)
    leaf=HERE.parent/('sol_registered_dispatch_'+tag+'_20261212')
    base=leaf.parent/'sol_registered_dispatch_b_20261212'
    active=Path(inspect.getfile(bench.InstancePriority)).resolve()
    assert active==leaf/'instance_priority.py'
    assert active.read_bytes()==(base/active.name).read_bytes()
    parent=source(base/'instance_priority.py','parent_ctrl')
    parent.advance_before_review=source(base/'oblique_approach.py','parent_gate').advance_before_review
    bench.old=parent
    dst=HERE/f'check_margin_{tag}_{n}'
    dst.mkdir(mode=0o700)
    item=bench.case(n)
    _,path,params=bench.evidence('native',item)
    cfg=bench.load(Path(path))['manifest']['arguments']
    scene=Path(cfg['dataset_dir'])/item['episode_id'].split('_ep')[0]
    goals=list(bench.load(scene/'goals.json')['goals'].values())
    lookup={g['object_id']:g for g in goals}
    env,ds,ep=bench.environment(path,params)
    try:
        bench._reset_environment(env,ep,ds)
        if holdout:
            old=bench.np.random.default_rng
            bench.np.random.default_rng=lambda x:old(x+127)
            try:rows,_=bench.sample(env.sim,goals,n,cfg['threshold'],3)
            finally:bench.np.random.default_rng=old
            freeze=dst/'starts_private.json'
            with freeze.open('x') as s:json.dump(dict(rows=rows),s)
        else:
            origin=HERE/f'test_approach_a_{n}'
            freeze=origin/'starts_private.json'
            rows=bench.load(freeze)['rows']
            pairs=bench.load(origin/'pairs_private.json')
            assert len(rows)==len(pairs)
        def stamp(path): return hashlib.sha256(path.read_bytes()).hexdigest()
        meta=dict(preregistered=not holdout,initial_states=stamp(freeze),version=tag,
            code={p.name:stamp(p) for p in (active,leaf/'view_margin.py',leaf/'oblique_approach.py',Path(bench.__file__),Path(__file__))})
        with (dst/'manifest.json').open('x')as f:json.dump(meta,f)
        outcomes=[]
        print('frozen',n,len(rows),flush=True)
        with (dst/'records_private.jsonl').open('x')as f:
            for i,row in enumerate(rows):
                def test(orig):
                    bench._reset_environment(env,ep,ds)
                    return bench.run_one(env,row,lookup[row['oid']],cfg['threshold'],orig)
                if holdout:prev=test(True)
                else:
                    assert pairs[i]['index']==i and pairs[i]['oid']==row['oid']
                    prev=pairs[i]['new']
                now=test(False)
                obj=dict(index=i,oid=row['oid'],band=row['band'],category=row['category'],previous=prev,current=now)
                outcomes.append(obj)
                print(json.dumps(obj),file=f,flush=True)
        assert len(outcomes)==len(rows)>0
        summary=dict(groups=len(rows),instances=len(set(x['oid'] for x in rows)),
            previous=sum(x['previous']['eligible'] for x in outcomes),current=sum(x['current']['eligible'] for x in outcomes),
            costs=sum(x['current']['moves']-x['previous']['moves']for x in outcomes),
            gains=sum(x['current']['eligible']and not x['previous']['eligible']for x in outcomes),
            losses=sum(x['previous']['eligible']and not x['current']['eligible']for x in outcomes),
            reasons=Counter(x['current']['reason']for x in outcomes))
        with (dst/'summary.json').open('x')as f:json.dump(summary,f)
        print(n,summary,flush=True)
    finally: env.close()

if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],len(sys.argv)>3)
