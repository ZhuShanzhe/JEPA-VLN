"""Post-episode registration/source audit, never imported by a navigation policy."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import os
import sys
import math
import numpy as np
from PIL import Image
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from omegaconf import OmegaConf
from evaluation.main import run_eval
from evaluation.main.evaluator import _env_action,_reset_environment

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'claim_fixed_budget_audit_20261201'))
from common import RT,read,lines,case,evidence,digest,put
sys.path.insert(0,str(RT/'analysis/visibility'))
from visibility_replay import view_signature


def environment(path,ep):
    args=read(path)['manifest']['arguments']
    group=Path(args['dataset_dir'])/ep['episode_id'].split('_ep')[0]
    ds=run_eval.load_custom_dataset(*(str(group/(n+'.json')) for n in ('episodes','queries','goals')),goal_type=args['goal_type'])
    item,=[i for i in ds if i.episode_id==ep['episode_id']]
    ds.episodes=[item]
    cfg=run_eval.load_habitat_config(args['config']);scene_root=Path(args['scene_root'])
    run_eval.configure_hm3d_scene_root(cfg,scene_root);run_eval.attach_resolved_scene_paths(ds,scene_root)
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for k in ('hfov','position','orientation','width','height'):
        sem[k]=rgb[k]
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
        cfg.habitat.simulator.agents.main_agent.sim_sensors['semantic']=sem
    return run_eval.Env(cfg),ds,item


def locate_sources(tr,motion):
    times=defaultdict(list)
    regular={}
    for t,row in enumerate(motion):
        assert row['step']==t
        f=row.get('mapping_frame_id')
        if f is not None:
            regular[t]=int(f)
            times[int(f)].append((t,int(f),'original_mapper_frame'))
    for d in tr['decisions']:
        t=d['step']
        for tool in d.get('tools',[]):
            resp=tool.get('response') or {};result=resp.get('result')
            if ((tool.get('request') or {}).get('name')=='capture_frame' and resp.get('ok') and
                isinstance(result,dict) and result.get('frame_id') is not None):
                f=int(result['frame_id'])
                times[f].append((t,f,'original_capture_frame'))
                if t in regular:
                    times[f].append((t,regular[t],'same_action_input_verified_capture_alias'))
    return times


def inspect_mask(mask,box,pix,ids,siblings):
    if not box or len(box)!=4 or not all(map(math.isfinite,box)):
        return dict(status='unusable_registered_box')
    x0,y0,x1,y1=map(float,box)
    if not (0<=x0<x1<=518 and 0<=y0<y1<=518):
        return dict(status='unusable_registered_box')
    size=mask.shape[0]
    assert mask.shape==(1280,1280)
    # Source coordinates describe an inclusive box of source pixel centres.
    s=size/518
    l,t=max(0,math.ceil(x0*s-.5)),max(0,math.ceil(y0*s-.5))
    r,b=min(size,math.ceil((x1+1)*s-.5)),min(size,math.ceil((y1+1)*s-.5))
    bb=mask[t:b,l:r]
    values,counts=np.unique(bb,return_counts=True)
    area={int(q):int(n) for q,n in zip(values,counts) if int(q) in siblings}
    out=dict(status='valid',box_area=int(bb.size),same_category_ids_in_box=sorted(area),
             eligible_pixel_fractions={i:round(v/bb.size,7) for i,v in area.items() if i in ids},
             anchor_id=None,anchor_in_box=False)
    if pix is None or len(pix)!=2 or not all(map(math.isfinite,pix)) or not all(0<=u<1000 for u in pix):
        return out
    # Mapper stores SAM-selected pixel as 1000 * index / source raster dimension.
    x,y=[float(u)*518/1000 for u in pix]
    if not(x0<=x<=x1 and y0<=y<=y1):
        return out
    out['anchor_in_box']=True
    xx,yy=(x+.5)*s-.5,(y+.5)*s-.5
    vals=mask[np.ix_([max(0,math.floor(yy)),min(size-1,math.ceil(yy))],[max(0,math.floor(xx)),min(size-1,math.ceil(xx))])]
    if np.all(vals==vals[0,0]):
        out['anchor_id']=int(vals[0,0])
    return out


def analyze(profile,n):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('GALLIUM_DRIVER')=='llvmpipe'
    assert 'mesa_software_only' in os.environ.get('LD_PRELOAD','')
    c=case(n);receipt,path,ep=evidence(profile,c);tr=ep['paper']['agent_trace'];steps=ep['paper']['steps']
    target=HERE/f'private/{profile}/{n}.json'
    if target.exists():
        prior=read(target);assert prior['sha']==receipt['result_sha256'] and prior['code_sha']==digest(Path(__file__))
        return
    captures=RT/'runs'/receipt['evidence']['server_run']/'mapping/diagnostics'/(ep['episode_id']+'_frames')
    motion=lines(path.parent/'agent/action_trace.jsonl')
    assert [t['actual_action']['id'] for t in motion]==[s['action'] for s in steps]
    times=locate_sources(tr,motion); obs={q['observation_id']:q for q in tr['observations']}
    claims=defaultdict(list)
    for q in tr['final_memory']['report_claims']:
        claims[q['step']].append(q)
    events=ep['report_events'];work=defaultdict(list);rows=[]
    for e in events:
        t=e['step']; cs=claims[t]
        row=dict(step=t,new=e['new_targets'],near=e['near_targets'],official_fp=e['is_false_positive'],iid=None,observations=[])
        rows.append(row)
        if len(cs)!=1:
            continue
        claim,=cs
        row['iid']=claim['instance_id']
        for oid in claim['observation_ids']:
            o=obs.get(oid);record=dict(oid=oid,hits=[]);row['observations'].append(record)
            if o is None or o['step']>t or o.get('frame_id') is None:
                continue
            fid=o['frame_id'];record['fid']=fid
            src={}
            for k,source_id,how in times.get(fid,[]):
                if k>o['step']:
                    continue
                pic=captures/f'rgb_{source_id:06d}.jpg'
                if pic.is_file() and (k not in src or source_id==fid):
                    src[k]=(pic,how)
            for k,(pic,how) in src.items():
                work[k].append((record,pic,how,o))
    if work:
        env,ds,item=environment(path,ep)
        try:
            _reset_environment(env,item,ds);agent=env.sim.get_agent(0);objs=env.sim.semantic_annotations().objects
            ids=set(map(int,item.target_object_ids))
            categories={objs[i].category.name().casefold() for i in ids}
            siblings={i for i,o in enumerate(objs) if o and o.category and o.category.name().casefold() in categories}
            assert ids<=siblings and all(int(objs[i].id.rsplit('_',1)[-1])==i for i in ids)
            for t,row in enumerate(steps[:max(work)+1]):
                state=agent.get_state()
                assert np.linalg.norm(state.position-row['position_before'])<.002
                if t in work:
                    frames=env.sim.get_sensor_observations()
                    rs=state.sensor_states['rgb'];ss=state.sensor_states['semantic']
                    assert np.allclose(rs.position,ss.position,atol=1e-6) and abs(abs(np.dot(rs.rotation.components,ss.rotation.components))-1)<1e-5
                    rendered=view_signature(frames['rgb']);mask=np.squeeze(frames['semantic'])
                    pose=np.r_[rs.position,rs.rotation.components].round(6).tolist()
                    for record,pic,how,o in work[t]:
                        with Image.open(pic) as im:
                            assert im.size==(1280,1280)
                            error=float(np.abs(rendered-view_signature(np.asarray(im.convert('RGB')))).mean())
                        if error<=3.0:
                            result=inspect_mask(mask,o.get('bbox'),o.get('pixel'),ids,siblings)
                            record['hits'].append(dict(capture_step=t,link=how,rgb_mae=round(error,4),pose=pose,**result))
                a=row['action']
                if a in (1,2,3):agent.act(getattr(HabitatSimActions,_env_action(a)))
                elif a in (4,5):env.task.actions[_env_action(a)].step(task=env.task)
                else:assert a in (0,6)
        finally:
            env.close()
    for row in rows:
        links=[];seen=[];same=[];anchors=[];shares=[]
        for o in row['observations']:
            hits=o['hits']
            if not hits or len({tuple(h['pose']) for h in hits})!=1 or hits[0]['status']!='valid':
                links.append(False);continue
            h=hits[0];links.append(True);seen.append(set(h['eligible_pixel_fractions']));same.append(set(h['same_category_ids_in_box']))
            anchors.append(h['anchor_id']);shares.append(h['eligible_pixel_fractions'])
        unique=set.intersection(*seen) if seen else set()
        sibling_union=set.union(*same) if same else set()
        majority=None
        if links and all(links) and len(sibling_union)==1 and len(unique)==1 and len(set(anchors))==1 and anchors[0] in unique:
            majority=anchors[0]
        strict=(len(row['near'])==len(row['new'])==1 and majority==row['new'][0])
        row.update(all_sources_verified=bool(links) and all(links),any_source_verified=any(links),registered_unique_eligible=majority,
                   credited_in_any_box=bool(set(row['new']).intersection(set.union(*seen) if seen else set())),
                   multiple_same_category_in_source=len(sibling_union)>1,strict_registered_credited=bool(strict),
                   strict_source_box_shares=([s[majority] for s in shares] if strict else []))
    put(target,dict(sha=receipt['result_sha256'],code_sha=digest(Path(__file__)),rows=rows))


if __name__=='__main__':analyze(sys.argv[1],int(sys.argv[2]))
