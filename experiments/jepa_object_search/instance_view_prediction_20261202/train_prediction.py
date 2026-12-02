"""House-disjoint future-region training and fixed geometric / direct-supervision controls."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from prediction import JointHead,geometry

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEED=50622
FOCAL=.5/math.tan(math.radians(37.5))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def basis(heading,pitch):
    h,p=np.radians([heading,pitch])
    c,s=np.cos(h),np.sin(h)
    return np.array([[-s,0,c],[-c*np.sin(p),np.cos(p),-s*np.sin(p)],
                     [c*np.cos(p),np.sin(p),s*np.cos(p)]])


def read(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def load_observations():
    old=ROOT/'jepa_reid_v20'
    actual=ROOT/'jepa_reid_v21'
    mf=old/'data/manifest.jsonl'
    a=read(mf)
    feats=torch.load(old/'model/features.pt',weights_only=True,map_location='cpu')
    geo=np.load(actual/'model/geometry_all.npz')
    assert digest(mf)==str(geo['manifest_sha256'])==feats['manifest_sha256']
    features=F.normalize(feats['features'][:,:768].float(),dim=-1).numpy()
    table=[]
    for i,point in zip(geo['ix'][geo['valid']],geo['xyz'][geo['valid']]):
        r=a[i]
        table.append(dict(split=r['split'],house=r['house'],group=r['instance'],view=r['view'],
                          category=r['category'],source_box=np.array(r['bbox'])/384,target_box=np.array(r['bbox'])/384,
                          xyz=point,cam=r['camera_xyz'],basis=basis(r['camera_heading_deg'],r['pitch_deg']),
                          heading=np.radians(r['camera_heading_deg']),feat=i,cohort='instance_crops'))
    v=actual/'data/frames.jsonl'
    d=actual/'detector/predictions.jsonl'
    packet=torch.load(actual/'model/proposals.pt',weights_only=True,map_location='cpu')
    assert packet['hashes']=={v.name:digest(v),d.name:digest(d)}
    detected={x['frame_id']:x['boxes'] for x in read(d)}
    matched={(r['frame'],r['instance']):(i+len(features),r) for i,r in enumerate(packet['records'])
             if r['instance'] and not r['jitter']}
    features=np.concatenate([features,F.normalize(packet['features'][:,:768].float(),dim=-1).numpy(),
                             np.zeros((1,768),dtype='f')])
    for r in read(v):
        T=np.array(r['T_world_from_camera'])
        B=T[:3,:3].T*np.array([[1],[-1],[1]])
        for obj in r['boxes']:
            sid=obj['instance']
            gt=np.asarray(obj['xyxy'])/384
            item=matched.get((r['frame_id'],sid))
            detbox=np.asarray(detected[r['frame_id']][item[1]['slot']]['xyxy'])/384 if item else None
            table.append(dict(split=r['split'],house=r['house'],group=r['sequence']+'#'+sid,view=r['view'],
                              category=r['category'],source_box=detbox,target_box=gt,xyz=item[1]['point'] if item else None,
                              cam=T[:3,3],basis=B,heading=np.arctan2(B[2,2],B[2,0]),
                              feat=item[0] if item else len(features)-1,cohort='actual_proposals'))
    return table,features


def build():
    obs,feature=load_observations()
    groups=defaultdict(list)
    split_house=defaultdict(set)
    for ob in obs:
        groups[(ob['cohort'],ob['group'])].append(ob)
        split_house[ob['split']].add(ob['house'])
    assert all(not split_house[s]&split_house[t] for s,t in [('train','val'),('train','test'),('val','test')])
    out=defaultdict(list)
    for cluster in groups.values():
        for a in cluster:
            if a['xyz'] is None: continue
            P=np.array(a['xyz'])
            src=a['basis']@(P-a['cam'])
            for b in cluster:
                if a['view']==b['view']: continue
                dst=b['basis']@(P-b['cam'])
                if not np.isfinite([src,dst]).all() or min(src[2],dst[2])<=.1: continue
                assert a['split']==b['split'] and a['house']==b['house']
                # Camera pose of the proposed action is the commanded evaluation input. The only 3-D
                # object position is the source crop's median-depth point. No target pose/box is read
                # by the model; the target object annotation and its visual crop supervise outputs.
                yaw=math.remainder(b['heading']-a['heading'],2*math.pi)
                out[a['split']].append((a['feat'],b['feat'],a['source_box'],src,dst,[yaw],[FOCAL]*2,
                                         b['target_box'],a['cohort'],a['house'],a['category']))
    packed={}
    for key,rows in out.items():
        columns=list(zip(*rows))
        packed[key]=[torch.from_numpy(np.array(x,dtype='int64' if i<2 else 'float32'))
                     for i,x in enumerate(columns[:8])]+[np.array(x) for x in columns[8:]]
    return packed,torch.from_numpy(feature)


def overlap(a,b):
    w=(torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0)
    area=w.prod(1)
    union=(a[:,2:]-a[:,:2]).clamp_min(0).prod(1)+(b[:,2:]-b[:,:2]).clamp_min(0).prod(1)-area
    return area/union.clamp_min(1e-8)


def rotate_future(dst,yaw,goal,a):
    # A yaw-only change at fixed camera location. Reproject the four annotated corners to
    # provide off-axis training targets. Exact for points; projected mask bounds can be looser.
    c,s=a.cos(),a.sin()
    x,y,z=dst.unbind(1)
    newdst=torch.stack([c*x-s*z,y,s*x+c*z],1)
    xy=torch.stack([goal[:,[0,1]],goal[:,[0,3]],goal[:,[2,1]],goal[:,[2,3]]],1)
    x=(xy[:,:,0]-.5)/FOCAL
    y=(.5-xy[:,:,1])/FOCAL
    denom=c[:,None]+s[:,None]*x
    u=.5+FOCAL*(c[:,None]*x-s[:,None])/denom.clamp_min(.1)
    v=.5-FOCAL*y/denom.clamp_min(.1)
    newbox=torch.stack([u.min(1).values,v.min(1).values,u.max(1).values,v.max(1).values],1).clamp(0,1)
    ok=(denom>.1).all(1)&(newdst[:,2]>.1)&((newbox[:,2:]-newbox[:,:2])>.02).all(1)
    return torch.where(ok[:,None],newdst,dst),yaw+torch.where(ok,a,0)[:,None],torch.where(ok[:,None],newbox,goal)


def fit(data,features,latent_weight):
    torch.manual_seed(SEED)
    model=JointHead()
    z=model.embed(features)
    train=data['train']
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    best=float('inf')
    for epoch in range(20):
        model.train()
        for ids in torch.randperm(len(train[0])).split(320):
            a,b,box,src,dst,yaw,f,goal=[v[ids] for v in train[:8]]
            # Same perturbations in both trained arms. Rotate half the candidate cameras off-axis
            # to prevent learning "predict the center"; do not use rotated images as visual targets.
            aug=torch.rand(len(ids))<.5
            angles=(torch.rand(len(ids))-.5)*.84*aug
            dst,yaw,goal=rotate_future(dst,yaw,goal,angles)
            pred,z_hat,_=model(z[a],box,src,dst,yaw,f)
            xy=pred.clamp(0,1)
            loss=(xy-goal).abs().mean()*2+(1-overlap(xy,goal)).mean()*.35
            ok=(z[b].norm(dim=1)>.5)&~aug
            if latent_weight and ok.any():
                loss+=latent_weight*(1-(z_hat[ok]*z[b[ok]]).sum(1)).mean()
            opt.zero_grad();loss.backward();opt.step()
        if epoch in (4,9,14,19):
            model.eval()
            with torch.no_grad():
                v=data['val'];pred,_,_=model(z[v[0]],*v[2:7])
                err=(1-overlap(pred.clamp(0,1),v[7])).mean().item()
            if err < best:
                best=err
                state={k:p.detach().clone() for k,p in model.state_dict().items()}
                best_epoch=epoch+1
    model.load_state_dict(state)
    return model.eval(),best_epoch


@torch.inference_mode()
def evaluate(d,raw,models):
    a,b,box,src,dst,yaw,f,goal=d[:8]
    z=models['joint'].embed(raw)
    pred={'copy_source_box':box}
    cos={}
    for name,m in models.items():
        p,zh,proj=m(z[a],box,src,dst,yaw,f)
        pred[name]=p.clamp(0,1)
        cos[name]=(zh*z[b]).sum(1)
    pred['depth_projection']=proj.clamp(0,1)
    cos['copy_source_box']=(z[a]*z[b]).sum(1)
    def score(select):
        ids=np.flatnonzero(select)
        if not len(ids): return None
        gt=goal[ids]
        gt_center=(gt[:,:2]+gt[:,2:])/2
        output={}
        for key,val in pred.items():
            arr=val[ids]
            ious=overlap(arr,gt)
            dist=((arr[:,:2]+arr[:,2:])/2-gt_center).norm(dim=1)
            row=dict(mean_iou=round(float(ious.mean()),4),iou_at_least_half=round(float((ious>=.5).float().mean()),4),
                     mean_center_image_units=round(float(dist.mean()),4))
            valid=(z[b[ids]].norm(dim=1)>.5)
            if key in cos and valid.any(): row['future_visual_cosine']=round(float(cos[key][ids][valid].mean()),4)
            output[key]=row
        return dict(pairs=len(ids),houses=len(set(d[9][ids])),methods=output)
    return dict(overall=score(np.ones(len(a),dtype=bool)),
                cohort={c:score(d[8]==c) for c in sorted(set(d[8]))},
                category={c:score(d[10]==c) for c in sorted(set(d[10]))})


def run():
    torch.set_num_threads(3)
    data,raw=build()
    joint,je=fit(data,raw,.3)
    direct,de=fit(data,raw,0)
    tmp=HERE/'view_location.tmp'
    torch.save(dict(state=joint.state_dict(),seed=SEED,epoch=je),tmp)
    path=HERE/'view_location.pt';tmp.replace(path)
    models={'joint':joint,'direct_same_arch':direct}
    report=dict(seed=SEED,epochs_selected_using_validation=dict(joint=je,direct=de),
                weights_sha256=digest(path),
                counts={s:dict(pairs=len(d[0]),houses=len(set(d[9])),categories=len(set(d[10])),
                              per_cohort=dict(Counter(d[8]))) for s,d in data.items()},
                test=evaluate(data['test'],raw,models),
                conditions='Only same-instance pairs visible in both views. Annotated proposals plus jitter-free detector proposals. Candidate camera pose is ideal commanded simulator pose. No future RGB, target box, semantic ID, or target-camera depth enters inference.')
    (HERE/'prediction_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(counts=report['counts'],overall=report['test']['overall'],cohort=report['test']['cohort'])),flush=True)


if __name__=='__main__':
    run()
