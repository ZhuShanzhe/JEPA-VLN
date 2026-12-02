"""Verify coordinate conventions and replay the exact four transmitted images without a VLM call."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RAW=HERE/'category_private'
for p in ('door_cue_schedule_20261202','door_disambiguation_20261202','private_sources/MOST-Nav'):
    sys.path.insert(0,str(ROOT/p))
from paired_native_split import PixelClient,mapper
from source_evidence import read_source
from mapping.sam_backend import SAMRefiner
from decision.vlm import VLMDecisionClient
from instance_regions import mark_source,select


def stats(m,target):
    return round(float((m&target).sum()/max(1,(m|target).sum())),4)


def run():
    torch.set_num_threads(4)
    choices=json.loads((RAW/'known_choices.json').read_bytes())
    trace=[json.loads(x) for x in (RAW/'region_trace.jsonl').read_bytes().splitlines()]
    assert len(trace)==4
    sam=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'),device='cpu')
    assert sam.load(),sam.disabled_reason
    server=mapper(sam,RAW)
    output=[]
    for i,r in enumerate(trace):
        case=choices[i//2]
        source=i%2==0
        key=case['src' if source else 'dst']
        rgb=read_source(PixelClient(server,i),i)
        meta,overlay=server.som_segment(i)
        cache={s['mask_id']:s for s in server._som_cache[i]['masks']}
        table={s['mask_id']:s for s in meta['masks']}
        rendered=np.ascontiguousarray(server._frame_rgb(i)[0])
        assert rendered.shape[:2]==(518,518)
        gt=np.load(RAW/f'holdout_{key}.npz')
        target=gt['semantic']==gt['target_id']
        raw=r['parsed_output']
        actual_sha=[]
        def recorded(prompt,images,trace_kind):
            actual_sha.extend([dict(label=name,sha1=hashlib.sha1(data).hexdigest()) for name,data in images])
            assert [(x['label'],x['sha1']) for x in actual_sha]==[(x['label'],x['sha1']) for x in r['images']]
            assert prompt==r['prompt']
            return raw
        local=VLMDecisionClient(enabled=False)
        local.chat_json=recorded
        goal={'wall_art':'Find the wall art.','chair':'Find the chairs.'}[case['category']]
        obs=SimpleNamespace(goal_text=goal,step_count=int(not source),episode_id='offline')
        roi=np.array(case['detector' if source else 'forecast'])*518
        previous=None if source else mark_source(read_source(PixelClient(server,i-1),i-1),np.array(case['reference'])*518)
        parsed=select(local,obs,rgb,overlay,meta['masks'],roi,previous=previous)
        comparisons=[]
        for a,b in zip(raw['objects'],parsed):
            mid=a['mask_id']
            row=table.get(mid)
            seg=cache.get(mid)
            xy=np.round(np.asarray(a['point'])*518/1000).astype(int).clip(0,517)
            normalized_id_box=row['bbox'] if row else None
            if row is not None:
                # The metadata and the raw SAM mask must be in exactly the same full-view coordinates.
                mask=seg['mask'];y,x=np.where(mask)
                measured=np.array([x.min(),y.min(),x.max()+1,y.max()+1])*1000/518
                assert np.max(np.abs(measured-row['bbox']))<=.051
            comparisons.append(dict(requested_mask_id=mid,parsed_mask_id=b['mask_id'],seed_0_1000=a['point'],
                seed_in_requested_mask=bool(seg['mask'][xy[1],xy[0]]) if seg else None,
                seed_on_target=bool(target[xy[1],xy[0]]),requested_mask_iou=stats(seg['mask'],target) if seg else None,
                requested_mask_bbox_0_1000=normalized_id_box))
        best=max(cache.values(),key=lambda s:stats(s['mask'],target))
        output.append(dict(category=case['category'],view='reference' if source else 'future',frame=key,
                    exact_transmitted_images=len(actual_sha),all_image_hashes_and_prompt_matched=True,
                    renderer_rgb_shape=list(rendered.shape[:2]),mask_metadata_exact=True,
                    best_available_id=best['mask_id'],best_available_iou=stats(best['mask'],target),choices=comparisons))
    result=dict(extra_api_calls=0,frames=output)
    (HERE/'category_input_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
