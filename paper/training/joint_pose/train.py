"""Encode paired HSSD observations, fine-tune future representation, validate by house."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from joint_pose import Encoder, PoseHead, ROOT, preprocess, rank, view_values, JointHead

HERE=Path(__file__).resolve().parent
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'


@torch.inference_mode()
def encode(encoder,images):
    outputs=[]
    for chunk in range(0,len(images),48):
        frames=torch.stack([preprocess(x) for x in images[chunk:chunk+48]]).to(DEVICE)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=DEVICE=='cuda'):
            result=encoder.forward_features(frames)['x_norm_clstoken']
        outputs.append(F.normalize(result.float(),dim=-1).cpu())
    return torch.cat(outputs) if outputs else torch.empty((0,768))


def pack(files,encoder):
    groups=set()
    rows=defaultdict(list)
    for file in files:
        split,house=file.stem.split('_',1)
        cache=file.with_suffix('.features.pt')
        with np.load(file,allow_pickle=False) as d:
            if not cache.is_file():
                encoded={'start':encode(encoder,d['source_crops']),'end':encode(encoder,d['target_crops'])}
                temp=cache.with_suffix('.tmp')
                torch.save(encoded,temp)
                temp.replace(cache)
            else:
                encoded=torch.load(cache,weights_only=True)
            src=encoded['start'][d['group']]
            label=d['target_index']
            dst=torch.zeros_like(src)
            dst[label>=0]=encoded['end'][label[label>=0]]
            data={'cls':src,'target_cls':dst}
            keys=('source_box','source_anchor','target_anchor','yaw','focal','aux','future_box','quality','cost','inplace')
            for key in keys:
                data[key]=torch.from_numpy(d[key].astype('float32'))
            data['source_quality']=torch.from_numpy(d['source_quality'][d['group']].astype('float32'))
            data['group']=torch.from_numpy(d['group']+len(groups))
            groups.update((house,int(g)) for g in set(d['group']))
            for field,value in data.items():
                rows[field].append(value)
            print(split,house,len(src),'encoded',flush=True)
    return {key:torch.cat(parts).to(DEVICE) for key,parts in rows.items()},len(groups)


def args(row,ids):
    return [row[k][ids] for k in ('source_box','source_anchor','target_anchor','yaw','focal')]


@torch.inference_mode()
def metrics(head,old,data):
    all_rows=slice(None)
    new,_,visible,quality=head(head.embed(data['cls']),*args(data,all_rows),data['aux'])
    baseline,_,_=old(old.embed(data['cls']),*args(data,all_rows))
    pred=(visible.sigmoid()*quality.sigmoid()).cpu().numpy()
    base=view_values(baseline.cpu().numpy())
    actual,cost,groups,source=(data[k].cpu().numpy() for k in ('quality','cost','group','source_quality'))
    good=data['target_anchor'][:,2].cpu().numpy()>.08
    pred=np.where(good,pred,-1)
    base=np.where(good,base,-1)
    stocks={'joint':pred,'legacy_head_same_menu':base}
    result=defaultdict(list)
    for g in np.unique(groups):
        inds=np.flatnonzero(groups==g)
        for name,stock in stocks.items():
            # Unit scale differs between the old box score and the new pixel-quality estimate.
            score=stock if name=='joint' else 4*stock
            i=inds[np.argmax(rank(score[inds],cost[inds]))]
            result[name].append((actual[i],actual[i]>source[i]+.04,cost[i],actual[i]>.10))
    return {name:dict(mean_quality=float(vals[:,0].mean()),improved=int(vals[:,1].sum()),
                      actions=float(vals[:,2].mean()),visible=int(vals[:,3].sum()))
            for name,records in result.items() for vals in [np.array(records)]}


def main():
    files=sorted((HERE/'samples_bound').glob('*.npz'))
    design=json.loads((ROOT/'new_view_20261129/view_design.json').read_text())['cohorts']
    for split,houses in design.items():
        assert {f.stem.split('_',1)[1] for f in files if f.stem.startswith(split+'_')}==set(houses),(split,files)
    torch.manual_seed(51209)
    encoder=Encoder(ROOT).base.to(DEVICE)
    sets,numbers={},{}
    for split in ('train','val','blind'):
        sets[split],numbers[split]=pack([x for x in files if x.stem.startswith(split+'_')],encoder)
    del encoder
    old=JointHead().eval().to(DEVICE)
    old.load_state_dict(torch.load(ROOT/'instance_view_prediction_20261202/view_location.pt',
                                   weights_only=True,map_location='cpu')['state'])
    head=PoseHead().to(DEVICE)
    head.load_state_dict(old.state_dict(),strict=False)
    optim=torch.optim.AdamW(head.parameters(),lr=.0007,weight_decay=.001)
    train=sets['train']
    winner=-1.
    for epoch in range(1,25):
        head.train()
        xs=[0.,0]
        for idx in torch.randperm(len(train['cls']),device=DEVICE).split(448):
            x=head.embed(train['cls'][idx])
            true=head.embed(train['target_cls'][idx])
            y=train['quality'][idx]
            known=y>0
            box,latent,v,q=head(x,*args(train,idx),train['aux'][idx])
            loss=F.binary_cross_entropy_with_logits(v,known.float())*.55+F.mse_loss(q.sigmoid(),y)*3
            if known.any():
                loss+=F.smooth_l1_loss(box[known].clamp(0,1),train['future_box'][idx][known])*3
                loss+=(1-(latent[known]*true[known]).sum(1)).mean()*.40
            optim.zero_grad();loss.backward();optim.step()
            xs[0]+=loss.item();xs[1]+=1
        head.eval()
        validate=metrics(head,old,sets['val'])
        crit=validate['joint']['mean_quality']-.015*validate['joint']['actions']
        if crit>winner:
            winner=crit
            best=epoch
            state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        print('epoch',epoch,round(xs[0]/xs[1],4),'validation',validate,flush=True)
    head.load_state_dict(state)
    temp=HERE/'joint_pose.tmp'
    torch.save({'state':state,'epoch':best},temp)
    temp.replace(HERE/'joint_pose.pt')
    dataset={}
    for split,row in sets.items():
        dataset[split]=dict(houses=len(design[split]),source_groups=numbers[split],
                            poses=len(row['group']),in_place=int(row['inplace'].sum()),
                            translated=int((1-row['inplace']).sum()),visible=int((row['quality']>0).sum()))
    report=dict(best_epoch=best,device=DEVICE,dataset=dataset,validation=metrics(head,old,sets['val']),
                heldout=metrics(head,old,sets['blind']),checkpoint_sha256=sha256((HERE/'joint_pose.pt').read_bytes()).hexdigest())
    (HERE/'training_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    main()
