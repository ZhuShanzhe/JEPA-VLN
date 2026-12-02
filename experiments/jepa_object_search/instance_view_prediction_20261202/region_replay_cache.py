"""Compute native SAM responses for frozen images once, without any language-model client."""
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

from cross_category import HERE,ROOT,DATA,RAW,rows,iou
sys.path[:0]=[str(ROOT/'door_cue_schedule_20261202'),str(ROOT/'private_sources/MOST-Nav')]
from mapping.sam_backend import SAMRefiner,mask_bbox
from paired_native_split import mapper,PixelClient
from source_evidence import read_source

OUT=RAW/'independent'


def seed_key(p):
    return ','.join(f'{n:.7f}' for n in p)


def main():
    os.umask(0o077);torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    old=json.loads((RAW/'known_choices.json').read_bytes())
    controls=json.loads((HERE/'region_control_freeze.json').read_bytes())['frames']
    lookup={r['frame_id']:r for r in rows(DATA/'frames.jsonl')}
    native=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'),device='cpu')
    assert native.load(),native.disabled_reason
    server=mapper(native,RAW)
    for i,key in enumerate([g[k] for g in old for k in ('src','dst')]+[r['frame'] for r in controls]):
        if (OUT/f'{i}.json').exists():continue
        orig=lookup[key]
        if i>3:
            file=RAW/'keyframes'/f'frame_{i}.png'
            Image.open(DATA/orig['rgb']).convert('RGB').save(file)
            server._keyframe_files[i]=str(file)
        client=PixelClient(server,i)
        rgb=read_source(client,i)
        cv2.imwrite(str(OUT/f'{i}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        meta,overlay=server.som_segment(i)
        assert len(meta['masks']) and overlay
        (OUT/f'{i}.jpg').write_bytes(overlay)
        native_masks=server._som_cache[i]['masks']
        segs={f"id{m['mask_id']}":m['mask'] for m in native_masks}
        prompt_suites={}
        state={}
        if i<4:
            prompt_suites['original']=json.loads((RAW/f'call_{i}.json').read_bytes())
        else:
            det=np.array(controls[i-4]['detector'])/384
            obj=max(orig['boxes'],key=lambda g:iou(det,np.array(g['xyxy'])/384),default=None)
            gt=np.array(obj['xyxy'])/384 if obj else None
            best=max(native_masks,key=lambda m:iou(np.array(m['bbox'])/518,gt)) if obj else None
            distractor=next((m for m in native_masks if obj and iou(np.array(m['bbox'])/518,gt)==0
                             and iou(np.array(m['bbox'])/518,det)==0),None)
            if (obj and iou(det,gt)>=.5 and best and iou(np.array(best['bbox'])/518,gt)>=.5 and distractor):
                def seed(m):
                    mask=m['mask'].astype(np.uint8)
                    padded=np.pad(mask,1)
                    y,x=np.unravel_index(np.argmax(cv2.distanceTransform(padded,cv2.DIST_L2,3)),padded.shape)
                    return ((np.array([x-1,y-1])+.5)*1000/518).round(3).tolist()
                for name,m,p in [('both_correct',best,best),('correct_id_drifted_point',best,distractor),
                                 ('wrong_id_correct_point',distractor,best),('both_wrong',distractor,distractor)]:
                    prompt_suites[name]=dict(objects=[dict(mask_id=m['mask_id'],point=seed(p),target_match='yes')])
                state.update(assigned_target_box=gt.tolist(),ground_truth_mode='official annotation bbox',
                             control_best_native_iou=round(iou(np.array(best['bbox'])/518,gt),4))
            else:state['unconstructible']=True
        seeds={}
        for answer in prompt_suites.values():
            for row in answer['objects']:
                p=row['point'];k=seed_key(p)
                if k in seeds:continue
                resp=client.prepare_pixels(i,[p],normalized=True)['candidates']
                if resp:
                    k2='seed'+str(len(seeds))
                    segs[k2]=client.stored[resp[0]['candidate_id']]['mask']
                    seeds[k]=k2
                else:seeds[k]=None
        np.savez_compressed(OUT/f'{i}.npz',**segs)
        (OUT/f'{i}.json').write_text(json.dumps(dict(frame=key,meta=meta['masks'],answers=prompt_suites,seeds=seeds,state=state)))
        print(i,key,len(segs),flush=True)


if __name__=='__main__':main()
