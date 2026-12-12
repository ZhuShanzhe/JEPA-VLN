"""Paired, isolated approach control test. Ground truth only seeds and scores the fixture."""
import argparse, sys, json, math, os
import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as Box
import cv2
import numpy as np
import quaternion
from replay_physical import (Controller, ReachedReview, MetricCameraMap, capture_bundle, vggt_rgb,
                            case, environment, evidence, _env_action, _reset_environment, digest, REF)
from evaluation.main.evaluator import _target_approach_distance
from instance_priority import InstancePriority
from metric_instance_geometry import target_ray
cv2.setNumThreads(1)
spec=importlib.util.spec_from_file_location("old_dispatch",REF/"instance_priority.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

def load(path):return json.loads(path.read_bytes())

def make_observation(raw,n,last):
    return Box(episode_id="isolated",max_steps=15,previous_action=last,step_count=n,
               rgb=np.ascontiguousarray(raw['rgb'][...,:3]),depth=raw['depth'].squeeze()/10.)

def geometry(obs):
    pack=capture_bundle(obs,120.,10.,0.,1.5,vggt_rgb)
    if pack is not None:assert pack.measured_pose is None
    return pack

def set_start(sim,p,y):
    q=quaternion.from_rotation_vector([0.,y,0.])
    if not sim.set_agent_state(p.tolist(),q,reset_sensors=True):raise RuntimeError('pose initialization')
    return sim.get_sensor_observations()

def propose(raw,oid):
    # Simulate an ideal accepted SAM mask, then discard it. Only a 2D box and
    # one robust interior pixel enter the unmodified RGB-D anchor estimator.
    seg=cv2.resize((raw["semantic"].squeeze()==oid).astype('uint8'),(518,518),interpolation=cv2.INTER_NEAREST)
    if seg.sum()<180:return
    _,r,_,(x,y)=cv2.minMaxLoc(cv2.distanceTransform(seg,cv2.DIST_L2,5))
    if r<4 or not (18<=x<500 and 18<=y<500):return
    ix,iy,w,h=cv2.boundingRect(seg)
    return dict(observed_bbox=[ix,iy,ix+w,iy+h],source_step=0,pixel=[(x+.5)/.518,(y+.5)/.518])

def distance(sim,oid,positions,views):
    return float(_target_approach_distance(sim.pathfinder,sim.get_agent_state().position,oid,positions,views))

def sample(sim,goals,number,threshold,max_each):
    rng=np.random.default_rng(61212+number)
    rows=[]; reason=Counter(); counts=Counter()
    for k in rng.permutation(len(goals)):
        g=goals[int(k)]
        category=g['category']
        if counts[category]>=max_each:continue
        oid=int(g['object_id']);center=np.array(g['position'])
        good=[x['agent_state']['position'] for x in g['view_points']]
        if not good:reason['no_viewpoints']+=1;continue
        positions={oid:center.tolist()};views={oid:good};found=0
        for band,(lo,hi) in enumerate(((2.2,3.95),(4.0,4.25))):
            for j in range(10):
                pick=np.array(good[int(rng.integers(len(good)))])
                direction=pick-center;direction[1]=0
                if np.linalg.norm(direction)<.2:continue
                point=center+direction/np.linalg.norm(direction)*rng.uniform(lo,hi)
                point[1]=pick[1]
                p=np.array(sim.pathfinder.snap_point(point))
                if not np.isfinite(p).all() or np.linalg.norm(p-point)>.36:continue
                delta=center-p
                offset=float(rng.choice([-1.,1.]))*float(rng.uniform(0,12) if band else rng.uniform(16,39))
                yaw=math.atan2(-delta[0],-delta[2])+math.radians(offset)
                raw=set_start(sim,p,yaw)
                roi=propose(raw,oid)
                if roi is None:continue
                obs=make_observation(raw,0,None);b=geometry(obs)
                if not b:continue
                ray=target_ray(b,roi['pixel'],roi['observed_bbox'])
                if ray is None:continue
                flat=math.hypot(ray[0],ray[2]*math.cos(math.radians(-15))+ray[1]*math.sin(math.radians(-15)))
                if not ((2.15<flat<=4.) if not band else (4.<flat<=4.25)):continue
                d=distance(sim,oid,positions,views)
                if not (np.isfinite(d) and threshold<d<=3.5+threshold):continue
                rows.append(dict(oid=oid,category=category,band=band,pose=p.tolist(),yaw=yaw,
                                initial=d,pixel=roi,source=digest(raw['rgb']),flat=flat))
                found+=1
                break
        if found:counts[category]+=1
        else:reason['no_valid_start']+=1
    return rows,reason

def run_one(env,row,goal,threshold,original):
    ctrl=old.InstancePriority if original else InstancePriority
    sim=env.sim; poses=[p['agent_state']['position'] for p in goal['view_points']]
    oid=int(row['oid']); start=np.array(row['pose'])
    raw=set_start(sim,start,row['yaw'])
    assert digest(raw['rgb'])==row['source']
    pitch=-15.;heading=0; last=None
    m=MetricCameraMap()
    b=geometry(make_observation(raw,0,last))
    m.add(b,last,pitch)
    agent=Controller(m,{'selected':row['pixel']},1,0,None,heading)
    agent._approach=agent._adjust_owner=agent.target_instance_id=None
    agent._active_frontier_key=agent._returning=agent._active_review=None
    agent.mode='explore';agent._detour_prefix=[]
    agent._nav_recovery_queue=[];agent._explore_recovery_queue=[]
    agent._instance_plan_failures={};agent._unreachable_instance_ids=set()
    agent._inbox={1:dict(at=1,wait=-1,attempts=0,fresh=True)}
    agent._cue_ready_instances={1}
    agent._pause_branch=lambda *_:None
    agent._clear_current_target=lambda:setattr(agent,'target_instance_id',None)
    agent._choose_intent=lambda obs:ctrl._choose_intent(agent,obs)
    actions=[]; status=None; reached=False; at_review=False; fails=0; minimum=float('inf')
    for n in range(1,16):
        # Stable repeated camera read at dispatch; this does not use a second motion.
        raw=sim.get_sensor_observations()
        obs=make_observation(raw,n,last);b=geometry(obs)
        if not b:status='no_depth';break
        m.add(b,last,pitch)
        agent._obstacle_heading=heading
        agent._obstacle_down=-pitch
        agent._obstacle_depth=obs.depth*10.
        cmd=None
        try:cmd=ctrl._priority_action(agent,obs)
        except ReachedReview:cmd='review'
        # All evaluation quantities below remain isolated from the control object.
        d=distance(sim,oid,{oid:goal['position']},{oid:poses})
        vis=int((raw['semantic'].squeeze()==oid).sum())
        ok=d<=threshold and vis>0
        minimum=min(minimum,d)
        reached|=ok
        if cmd=='review':
            at_review=ok
            status='ready_in_range' if ok else ('lost_target' if not vis else 'review_outside')
            break
        if cmd is None:
            status=next((e.get('reason') for e in reversed(agent.logs) if e['event']=='intent_released'),'not_admitted')
            break
        if len(actions)>=14:status='budget';break
        if cmd==1 and agent._clearance(obs,0)!='clear':
            status='needs_outer_obstacle_guard';break
        assert cmd in (1,2,3,4,5)
        before=sim.get_agent_state().position.copy()
        env.step(_env_action(cmd))
        actions.append(cmd);last=cmd
        heading=(heading+(cmd==2)-(cmd==3))%12
        pitch+=30*((cmd==4)-(cmd==5))
        if cmd==1 and np.linalg.norm(sim.get_agent_state().position-before)<.1:
            fails+=1;status='blocked_translation';break
    return dict(reason=status or 'budget',moves=len(actions),forward=actions.count(1),reached=bool(reached),
        eligible=bool(at_review),min_d=round(float(minimum),5),bumps=fails,
        corrected=any(e.get('reason')=='oblique_range_correction'for e in agent.logs))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('case',type=int);ap.add_argument('folder',type=Path);ap.add_argument('--per-class',type=int,default=3)
    args=ap.parse_args();n=args.case; work=args.folder
    os.umask(0o077);work.mkdir(exist_ok=True)
    item=case(n);_,path,base=evidence('native',item)
    cfg=load(Path(path))['manifest']['arguments']
    scene=Path(cfg['dataset_dir'])/item['episode_id'].split('_ep')[0]
    goals=list(load(scene/'goals.json')['goals'].values());lookup={g['object_id']:g for g in goals}
    env,ds,ep=environment(path,base)
    try:
        _reset_environment(env,ep,ds)
        freeze=work/'starts_private.json'
        if not freeze.exists():
            rows,skips=sample(env.sim,goals,n,cfg['threshold'],args.per_class)
            with freeze.open('x') as f:json.dump(dict(rows=rows,skips=skips),f)
        rows=load(freeze)['rows']
        print('frozen',n,len(rows),len(set(r['oid']for r in rows)),flush=True)
        pairs=[]
        for i,row in enumerate(rows):
            values=[]
            for original in (True,False):
                _reset_environment(env,ep,ds)
                values.append(run_one(env,row,lookup[row['oid']],cfg['threshold'],original))
            pair=dict(index=i,oid=row['oid'],category=row['category'],band=row['band'],old=values[0],new=values[1])
            pairs.append(pair)
            (work/'pairs_private.json').write_text(json.dumps(pairs))
        agg=dict(count=len(rows),instances=len(set(r['oid']for r in rows)),categories=len(set(r['category']for r in rows)),
            old=Counter(p['old']['reason']for p in pairs),new=Counter(p['new']['reason']for p in pairs),
            gain=sum(not p['old']['eligible'] and p['new']['eligible']for p in pairs),
            loss=sum(p['old']['eligible'] and not p['new']['eligible']for p in pairs))
        with (work/'summary.json').open('x')as f:json.dump(agg,f)
        print('result',n,agg,flush=True)
    finally:env.close()
if __name__=='__main__':main()
