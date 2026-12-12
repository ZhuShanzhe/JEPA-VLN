"""Check each last, already paid physical observation after low displacement.

The original diagnostic stops early on low displacement. Only read its last
sensor frame. No additional move or increase in the original budget.
"""
from pathlib import Path
from collections import Counter
import inspect,json,sys
import numpy as np
import multi_approach as m
from compare_margin import source

HERE=Path(__file__).resolve().parent
ORIG=m.old

def check(env,row,goal,threshold,base,recorded):
    sim=env.sim
    targets={row['oid']:goal['position']}
    views={row['oid']:[x['agent_state']['position']for x in goal['view_points']]}
    ctrl=m.InstancePriority if base is None else base.InstancePriority
    if base is not None:m.old=base
    old=ctrl._priority_action
    held={}
    def save(a,obs):
        held.update(agent=a,obs=obs,position=sim.get_agent_state().position.copy())
        return old(a,obs)
    ctrl._priority_action=save
    try:r=m.run_one(env,row,goal,threshold,base is not None)
    finally:ctrl._priority_action=old
    assert r==recorded,(r,recorded)
    a=held['agent'];prev=held['obs']
    assert prev.step_count==r['moves'] and r['moves']<=14
    raw=sim.get_sensor_observations()
    d=m.distance(sim,row['oid'],targets,views)
    px=int(np.count_nonzero(raw['semantic']==row['oid']))
    moved=np.linalg.norm(sim.get_agent_state().position-held['position'])
    assert moved<.10
    n=prev.step_count+1
    obs=m.make_observation(raw,n,1)
    assert n<=obs.max_steps
    a._last_motion_failed=True
    a._obstacle_depth=obs.depth*10.
    b=m.geometry(obs)
    request=False;gate='no_depth';clear=0
    if b is not None:
        a._metric_instance_camera.add(b,1,-a._obstacle_down)
        info=a._local_view(obs,1)
        gate=info[4] if info else 'alignment_lost'
        try:
            cmd=old(a,obs)
            assert cmd not in (1,2,3,4,5) or not request
        except m.ReachedReview:
            request=True
            clear=int(a.logs[-1]['support'])
    return dict(eligible=bool(px and d<=threshold and request),duration=r['moves'],dist=round(float(d),5),
            moved=round(float(moved),5),visible_px=px,requested=request,gate=gate,support=clear)

def main(tag):
    current=HERE.parent/f'sol_registered_dispatch_{tag}_20261212'
    assert Path(inspect.getfile(m.InstancePriority)).resolve()==current/'instance_priority.py'
    base=HERE.parent/'sol_registered_dispatch_b_20261212'
    par=source(base/'instance_priority.py','parent_ctrl')
    par.advance_before_review=source(base/'oblique_approach.py','parent_gate').advance_before_review
    _,manifest,_=m.evidence('native',m.case(14))
    cfg=m.load(Path(manifest))['manifest']['arguments']
    excluded={m.case(i)['episode_id'].split('_ep')[0] for i in (1,14,21,32,39)}
    dirs=sorted(p.parent for p in Path(cfg['dataset_dir']).glob('*/goals.json') if p.parent.name not in excluded)
    assert len(dirs)==31
    out=[]
    for i in list(range(len(dirs)))+[-1,-14,-21,-39,-32]:
        if i>=0:
            root=HERE/f'cross_scene_{tag}'/f'house_{i:02d}'
            rows=m.load(root/'cases_private.json')
            records=[m.load(root/f'paired_{j:02d}_private.json') for j in range(len(rows))]
            scene=dirs[i];ep=m.load(scene/'episodes.json')['episodes'][0]
        else:
            root=HERE/f'check_margin_{tag}_{-i}'
            ep=m.case(-i)
            scene=Path(cfg['dataset_dir'])/ep['episode_id'].split('_ep')[0]
            home=HERE/f'test_approach_a_{-i}'
            rows=m.load((home if home.exists() else root)/'starts_private.json')['rows']
            alt=[json.loads(s)for s in (root/'records_private.jsonl').read_bytes().splitlines()]
            records=[dict(parent=x['previous'],new=x['current']) for x in alt]
            if home.exists():
                for r0,r1 in zip(m.load(home/'pairs_private.json'),records):r1['old']=r0['old']
        jobs=[(j,key,v)for j,r in enumerate(records)for key,v in r.items()if key in ('old','parent','new') and v['reason']=='blocked_translation']
        if not jobs:continue
        goals={g['object_id']:g for g in m.load(scene/'goals.json')['goals'].values()}
        env,ds,item=m.environment(manifest,ep)
        try:
            for j,key,v in jobs:
                m._reset_environment(env,item,ds)
                y=check(env,rows[j],goals[rows[j]['oid']],cfg['threshold'],dict(old=ORIG,parent=par,new=None)[key],v)
                out.append(dict(home=i,pair=j,version=key,**y))
                if key=='new':print('check',i,j,y,flush=True)
        finally:env.close()
    print('done',Counter((x['home']>=0,x['version'],x['eligible'])for x in out),flush=True)
    with (HERE/f'low_motion_{tag}_private.json').open('x')as f:json.dump(out,f)
if __name__=='__main__':main(sys.argv[1])
