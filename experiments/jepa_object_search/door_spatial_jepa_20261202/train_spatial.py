"""Train and compare spatial JEPA, image-only JEPA, and position-only matching."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from spatial_head import Encoder, SpatialHead, ViewHead, encode, raster_inputs, view

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'door_training_20261202'))
from synthetic_doors import P, SIZE, SPLITS, U, V, box_of, render, scene, yaw_to
from train import choose_threshold, describe


def close_instances(index, rng):
    """Move planar instances onto varied adjacent layouts without changing their widths."""
    data=scene(index)
    if index%5 == 0:
        return data
    old=data['doors']
    sep=[.5*(old[j][2]+old[j+1][2])+rng.uniform(.08,.53) for j in range(2)]
    middle=rng.uniform(-.6,.6)
    positions=(middle-sep[0],middle,middle+sep[1])
    left=[0.]
    right=[0.]
    for x,(orig,_,w,_) in zip(positions,old):
        for offset in (-w/2,w/2):
            left.append((x+offset+4)*P)
            right.append((orig+offset+4)*P)
    xs=np.arange(data['wall'].shape[1])
    left.append(xs[-1])
    right.append(xs[-1])
    sample=np.interp(xs,left,right).round().astype(int)
    data['wall']=np.ascontiguousarray(data['wall'][:,sample])
    data['mask']=np.ascontiguousarray(data['mask'][:,sample])
    data['doors']=[(x,y,w,h) for x,(_,y,w,h) in zip(positions,old)]
    return data


def trajectories_for(room,rng):
    for i,(tx,_,_,_) in enumerate(room['doors'],1):
        x=tx+rng.uniform(-.35,.35)
        z=4-rng.uniform(.48,1.02)
        base=yaw_to(x,z,tx)
        views=[(x,z,base+o) for o in (-.55,-.12,.4)]
        for offset in (-1.10,-.48,.38,1.02):
            x=tx+offset+rng.uniform(-.2,.2)
            z=4-rng.uniform(1.1,3.15)
            views.append((x,z,yaw_to(x,z,tx)+rng.uniform(-.38,.38)))
        yield from ((j,i,*camera) for j,camera in enumerate(views))


def samples(room,rng,shared):
    regular=trajectories_for(room,rng)
    if not shared:
        return regular
    expanded=list(regular)
    for j in range(7,13):
        x=rng.uniform(-.55,.55)
        z=4-rng.uniform(1.15,3.3)
        yaw=yaw_to(x,z,room['doors'][1][0])+rng.uniform(-.62,.62)
        expanded.append((j,None,x,z,yaw))
    return expanded


def observations(shared=False):
    for split, ids in SPLITS.items():
        for index in ids:
            rng=np.random.default_rng(33073+index)
            room=close_instances(index,rng)
            if index%12==0:
                print('encoding room',index,flush=True)
            trajectories=samples(room,rng,shared)
            for j,target,x,z,yaw in trajectories:
                height=1.28+rng.uniform(-.16,.16)
                pitch=rng.uniform(-.15,.15)
                rgb,sem,depth=render(room,x,z,yaw,height,pitch,rng.uniform(.78,1.2))
                for i in ([target] if target else range(1,4)):
                    tx=room['doors'][i-1][0]
                    box=box_of(sem,i)
                    if box is None or np.prod(box[2:]-box[:2])>.7*SIZE**2:
                        continue
                    rows=[(box,'full')]
                    if j in (2,4,6):
                        l,t,r,b=box
                        part=np.array([l+(r-l)//4,t+(b-t)//5,r-(r-l)//5,b-(b-t)//6])
                        rows.append((part,'partial'))
                    sy,cy=math.sin(yaw),math.cos(yaw)
                    sp,cp=math.sin(pitch),math.cos(pitch)
                    for used,kind in rows:
                        if min(used[2:]-used[:2])<8:
                            continue
                        mask=sem==i
                        l,t,r,b=used
                        mask[:t]=False; mask[b:]=False; mask[:,:l]=False; mask[:,r:]=False
                        if mask.sum()<32:
                            continue
                        d,u,v=depth[mask],U[mask],V[mask]
                        fx,fy,fz=cy*u-sy*(cp-sp*v),sp+cp*v,sy*u+cy*(cp-sp*v)
                        point=np.median(np.stack((x+d*fx,-z-d*fz,height+d*fy),axis=-1),axis=0)
                        camera=np.array((x,-z,height))
                        heading=math.remainder(-math.pi/2-yaw,2*math.pi)
                        meta=dict(split=split,house=index,instance=i,category=room['category'],
                                  pose=j,crop=kind,wall_x=tx)
                        nominal=view(camera,heading,point,float(np.std(d)),used,rgb.shape[:2])
                        yield meta,nominal,raster_inputs(rgb,used)


def collect(device, shared):
    encoder=Encoder(ROOT).eval().to(device)
    rows,spatial,rasters,local,scenes=[],[],[],[],[]
    for meta,geometry,raster in observations(shared):
        rows.append(meta)
        spatial.append(geometry)
        rasters.append(raster)
        if len(rasters)==30:
            a,b=encode(encoder,rasters)
            local.append(a.cpu())
            scenes.append(b.cpu())
            rasters.clear()
    if rasters:
        a,b=encode(encoder,rasters)
        local.append(a.cpu())
        scenes.append(b.cpu())
    return rows,torch.from_numpy(np.stack(spatial)),torch.cat(local),torch.cat(scenes)


def build_pairs(rows, split):
    rng=np.random.default_rng(72110)
    houses={}
    for i,row in enumerate(rows):
        if row['split']==split:
            houses.setdefault(row['house'],{}).setdefault(row['instance'],[]).append(i)
    pairs=[]
    for group in houses.values():
        for identity,views in group.items():
            others=[j for i,indices in group.items() if i!=identity for j in indices]
            for a in views:
                positives=[j for j in views if rows[j]['pose']!=rows[a]['pose']]
                for j in rng.permutation(positives)[:5]:
                    matched=[k for k in others if rows[k]['pose']==rows[j]['pose'] and rows[k]['crop']==rows[j]['crop']]
                    pool=matched or others
                    # For shared views, pair to the neighboring leaf in the exact same
                    # candidate camera frame, with identical motion for both labels.
                    k=int(rng.choice(pool))
                    pairs.extend(((a,j,1),(a,k,0)))
    return np.asarray(pairs,np.int64)


def disturb(geometry, rng, stress=False):
    data=geometry.clone()
    n=len(data)
    clipped=torch.cat((data[:,8:10],1-data[:,10:12]),dim=1).amin(dim=1).numpy()<.012
    camera_std=.075 if stress else .04
    point_std=np.where(clipped,.25,.12)*(1.55 if stress else 1.)
    # A few well-looking depth estimates still have an erroneous center.
    point_std+=np.where(rng.random(n)<.13,.28,0)
    data[:,:3]+=torch.from_numpy(rng.normal(0,camera_std,(n,3))).float()
    data[:,3]+=torch.from_numpy(rng.normal(0,.07 if stress else .04,n)).float()
    data[:,4:7]+=torch.from_numpy(rng.normal(0,point_std[:,None],(n,3))).float()
    data[rng.random(n)<(.24 if stress else .13),4:8]=float('nan')
    return data


def args_for(pairs, local, scenes, geom):
    i,j=pairs[:,:2].T
    return local[i],local[j],scenes[i],scenes[j],geom[i],geom[j]


@torch.inference_mode()
def predict(model,pairs,local,scenes,geom):
    scores=[]
    for batch in np.array_split(pairs,max(1,math.ceil(len(pairs)/512))):
        logits,_,_=model(*args_for(batch,local,scenes,geom))
        scores.append(logits.sigmoid().cpu().numpy())
    return np.concatenate(scores)


@torch.inference_mode()
def legacy(model,pairs,features,geom):
    scores=[]
    for batch in np.array_split(pairs,max(1,math.ceil(len(pairs)/512))):
        i,j=batch[:,:2].T
        yaw=torch.rad2deg(geom[i,3]-geom[j,3])
        scores.append(model(features[i],features[j],yaw)[0].sigmoid().cpu().numpy())
    return np.concatenate(scores)


def compare_groups(rows,pairs,scores,threshold):
    test=describe(pairs[:,2],scores,threshold)
    for name in ('door','cabinet_door','access_panel'):
        selected=np.asarray([rows[i]['category']==name for i in pairs[:,0]])
        test[name]=describe(pairs[selected,2],scores[selected],threshold)
    negatives=np.asarray([y==0 and abs(rows[i]['wall_x']-rows[j]['wall_x'])<=1.40 for i,j,y in pairs])
    test['adjacent_negative']={'n':int(negatives.sum()),'false_matches':int((scores[negatives]>=threshold).sum())}
    return test


def main():
    robust = sys.argv[1:] == ['robust']
    if sys.argv[1:] and not robust:
        raise ValueError('expected robust or no argument')
    torch.manual_seed(17721)
    torch.set_num_threads(4)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    suffix='_shared' if robust else ''
    cache=HERE/f'synthetic_spatial_features{suffix}.pt'
    if cache.exists():
        rows,geom,local,scenes=torch.load(cache,weights_only=True)
    else:
        rows,geom,local,scenes=collect(dev,robust)
        torch.save((rows,geom,local,scenes),cache.with_suffix('.tmp'))
        cache.with_suffix('.tmp').replace(cache)
    local,scenes=local.to(dev),scenes.to(dev)
    pairs={split:build_pairs(rows,split) for split in SPLITS}
    val=disturb(geom,np.random.default_rng(30736),stress=False).to(dev)
    test=disturb(geom,np.random.default_rng(94661),stress=False).to(dev)
    stress=disturb(geom,np.random.default_rng(6912),stress=True).to(dev)
    old=torch.load(ROOT/'door_training_20261202/door_jepa.pt',weights_only=True,map_location='cpu')
    prior=ViewHead().to(dev).eval()
    prior.load_state_dict(old['state_dict'])
    p=pairs['test']
    val_prior=legacy(prior,pairs['val'],local,val)
    old_scores=legacy(prior,p,local,test)
    prior_thr=choose_threshold(pairs['val'][:,2],val_prior)
    report=dict(rooms={k:len(v) for k,v in SPLITS.items()},observations=len(rows),
                pairs={s:len(x) for s,x in pairs.items()},legacy_threshold_published=float(old['threshold']),
                legacy_threshold_same_validation=prior_thr,
                legacy_published=compare_groups(rows,p,old_scores,old['threshold']),
                legacy_recalibrated=compare_groups(rows,p,old_scores,prior_thr),variants={})
    for mode in (('bounded','geometry') if robust else ('joint','image','geometry')):
        rng=np.random.default_rng(663)
        torch.manual_seed(17721)
        head=SpatialHead(mode).to(dev)
        if mode!='geometry':
            head.visual.load_state_dict(old['state_dict'])
        optim=torch.optim.AdamW(head.parameters(),lr=.00065,weight_decay=.015)
        best=(-1,None)
        for epoch in range(28):
            noisy=disturb(geom,rng,stress=epoch%3==0).to(dev)
            batchset=rng.permutation(pairs['train'])
            head.train()
            for batch in np.array_split(batchset,math.ceil(len(batchset)/300)):
                logits,appearance,context=head(*args_for(batch,local,scenes,noisy))
                truth=torch.as_tensor(batch[:,2],device=dev).float()
                loss=F.binary_cross_entropy_with_logits(logits,truth)
                if mode!='geometry':
                    positives=truth.bool()
                    loss=loss+1.2*(1-appearance[positives]).mean()+.5*(1-context[positives]).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
                optim.step()
            head.eval()
            val_scores=predict(head,pairs['val'],local,scenes,val)
            threshold=choose_threshold(pairs['val'][:,2],val_scores)
            recall=describe(pairs['val'][:,2],val_scores,threshold)['tpr']
            if recall>best[0]:
                state={k:t.detach().cpu().clone() for k,t in head.state_dict().items()}
                best=(recall,dict(mode=mode,threshold=threshold,state_dict=state,epoch=epoch+1))
            if epoch%4==3:
                print(mode,epoch+1,round(recall,4),round(threshold,4),flush=True)
        pack=best[1]
        torch.save(pack,HERE/f'{mode}{suffix}.pt')
        head.load_state_dict(pack['state_dict'])
        blocked=test.clone()
        blocked[:,4:8]=float('nan')
        report['variants'][mode]=dict(threshold=pack['threshold'],epoch=pack['epoch'],
            test=compare_groups(rows,p,predict(head,p,local,scenes,test),pack['threshold']),
            stress=compare_groups(rows,p,predict(head,p,local,scenes,stress),pack['threshold']),
            depth_missing=compare_groups(rows,p,predict(head,p,local,scenes,blocked),pack['threshold']))
    (HERE/f'synthetic_results{suffix}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
