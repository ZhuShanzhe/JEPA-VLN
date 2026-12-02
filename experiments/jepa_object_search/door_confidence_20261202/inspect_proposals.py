"""Offline attribution of the saved split requests for the original door clip."""
import ast
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_positive_report_20261202'))
from replay_positive import environment, case, evidence, _reset_environment, _env_action, HabitatSimActions
from summary_closed import run_data


def crop_stats(sem,box,targets):
    h,w=sem.shape
    l,t,r,b=np.rint(np.asarray(box)*[w,h,w,h]/1000).astype(int)
    part=sem[max(0,t):min(h,b),max(0,l):min(w,r)]
    if not part.size:
        return {}
    target=np.isin(part,targets).sum()
    return dict(purity=round(float(target/part.size),4),coverage=round(float(target/max(1,np.isin(sem,targets).sum())),4))


def main():
    folder=HERE/'trials/confidence_tiers'
    data,events=run_data(folder)
    receipt,=folder.glob('*/accepted.json')
    rid=json.loads(receipt.read_bytes())['run_id']
    calls=[json.loads(l) for l in (ROOT/'mapping_runtime/runs'/rid/'agent/vlm_calls.jsonl').read_bytes().splitlines()]
    _,path,ep=evidence('fixed_jepa',case(32))
    env,ds,item=environment(path,ep)
    target_ids=list(map(int,item.target_object_ids))
    actions=ep['paper']['steps'][:data['cut']]+data['events']
    try:
        _reset_environment(env,item,ds)
        images=[];semantics=[]
        categories={int(obj.id.split('_')[-1]):obj.category.name() for obj in env.sim.semantic_scene.objects if obj and obj.category and obj.id.split('_')[-1].isdigit()}
        for row in actions:
            sensors=env.sim.get_sensor_observations()
            images.append(cv2.resize(sensors['rgb'][...,:3],(160,160),interpolation=cv2.INTER_AREA).astype(float))
            semantics.append(np.squeeze(sensors['semantic']).copy())
            a=row['action']
            if a in (1,2,3):
                env.sim.get_agent(0).act(getattr(HabitatSimActions,_env_action(a)))
            elif a in (4,5):
                env.task.actions[_env_action(a)].step(task=env.task)
    finally:
        env.close()
    out={}
    for call in (c for c in calls if c['kind']=='door_instance_split'):
        step=call['context']['step']
        prompt=call['prompt']
        allowed=dict(ast.literal_eval(re.search(r'coordinates: (\[.*?\])\. The detail',prompt).group(1)))
        extent=ast.literal_eval(re.search(r'detail crop covers (\[[^\]]+\])',prompt).group(1))
        hints=re.search(r'prior map locations (\[.*?\])\.',prompt)
        markers=ast.literal_eval(hints.group(1)) if hints else []
        ground=next(img for img in call['images'] if img['label']=='current_observation')
        saved=cv2.cvtColor(cv2.imread(ground['saved_path']),cv2.COLOR_BGR2RGB)
        src=cv2.resize(saved,(160,160),interpolation=cv2.INTER_AREA).astype(float)
        distances=[float(np.median(abs(src-img).mean(2))) for img in images[:step+1]]
        best=min(distances)
        idx=max(i for i,d in enumerate(distances) if d==best)
        sem=semantics[idx]
        sh,sw=sem.shape
        def point(x,y):
            iy,ix=np.clip(np.rint([y*sh/1000,x*sw/1000]).astype(int),[0,0],[sh-1,sw-1])
            obj_id=int(sem[iy,ix])
            return dict(on_target=obj_id in target_ids,category=categories.get(obj_id,'unlabeled'))
        ys,xs=np.where(np.isin(sem,target_ids))
        visible_box=[] if not len(xs) else np.round([min(xs)*1000/sw,min(ys)*1000/sh,(max(xs)+1)*1000/sw,(max(ys)+1)*1000/sh],1).tolist()
        checked=[]
        for c in call['parsed_output']['doors']:
            x,y=c['point']
            checked.append(dict(white=c['white'],mask=c['mask_id'],allowed=c['mask_id'] in allowed,point=point(x,y)))
        opts={str(i):crop_stats(sem,b,target_ids) for i,b in allowed.items()}
        extra={}
        if markers:
            arr=np.asarray([[m[1],m[2]] for m in markers])
            roi=np.clip(np.r_[arr.min(0)-np.array([85,100])*1000/518,arr.max(0)+np.array([85,100])*1000/518],0,1000)
            enlarged=np.clip(roi+[-115,-115,115,115],0,1000)
            for d,c in zip(checked,call['parsed_output']['doors']):
                xy=np.array(c['point'])
                d['within_seed_limit']=bool(np.all((xy>=enlarged[:2])&(xy<=enlarged[2:])))
            extra=dict(roi=np.round(roi).astype(int).tolist(),roi_truth=crop_stats(sem,roi,target_ids),hints=[point(x,y) for _,x,y in markers])
        out[str(step+1)]=dict(matched_action=idx+1,median_rgb_difference=round(best,2),current_frame_difference=round(distances[-1],2),
                              visible_pixels=len(xs),frame_pixels=sh*sw,visible_box=visible_box,
                              detail_truth=crop_stats(sem,extent,target_ids),choices=checked,options=opts,**extra)
    (HERE/'proposal_trace_private.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,v in out.items():
        print(k,json.dumps({s:t for s,t in v.items() if s!='options'}),flush=True)
        print('boxes',sorted(v['options'].items(),key=lambda q:-q[1]['purity'])[:4],flush=True)


if __name__=='__main__':
    main()
