"""Two single-draw image checks with only the prior current-frame rectangle removed."""
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from full_frame_ceiling import ACTIONS, HERE, PREVIOUS, ROOT, read, records


def main():
    sys.path.insert(0,str(ROOT/'private_sources/MOST-Nav'))
    from decision.vlm import VLMDecisionClient
    from mapping.server import MappingServer
    from mapping.sam_backend import SAMRefiner,render_som_overlay
    client=VLMDecisionClient.from_env()
    assert client.enabled and client.model=='gpt-4o-2024-11-20'
    receipt, = (PREVIOUS/'trials/instance_mask_handoff').glob('*/accepted.json')
    agent=ROOT/'mapping_runtime/runs'/read(receipt)['run_id']/'agent'
    saved={r['context']['step']+1:r for r in records(agent/'vlm_calls.jsonl') if r.get('kind')=='instance_region_review' and r.get('ok')}
    hints={r['step']+1:r for r in records(agent/'persistent_revisit.jsonl') if r['event']=='instance_region_hint'}
    folder=HERE/'opportunity_private'
    client.set_trace_path(str(folder/'unmarked_calls.jsonl'))
    sam=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'),device='cuda')
    assert sam.load(),sam.disabled_reason
    checks=[]
    for n in ACTIONS:
        old=saved[n]
        inputs=old['images']
        assert [x['label'] for x in inputs]==['current_observation','numbered_masks','reference_instance']
        image=MappingServer._vggt_frame_grid(np.load(folder/f'image_{n}.npz')['image'])
        masks=sam.segment_all(image)
        jpeg=render_som_overlay(image,masks)
        assert hashlib.sha1(jpeg).hexdigest()==inputs[1]['sha1']
        ok,enc=cv2.imencode('.jpg',cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85]); assert ok
        rgb=cv2.cvtColor(cv2.imdecode(enc,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        rgb=cv2.resize(rgb,(518,518),interpolation=cv2.INTER_AREA)
        roi=np.asarray(hints[n]['region'])*518
        marked=rgb.copy();cv2.rectangle(marked,tuple(roi[:2].astype(int)),tuple(roi[2:].astype(int)),(255,158,0),2)
        assert hashlib.sha1(client.encode_rgb(marked)).hexdigest()==inputs[0]['sha1'], 'original marked RGB differs'
        previous=Path(inputs[2]['saved_path']).read_bytes(); assert hashlib.sha1(previous).hexdigest()==inputs[2]['sha1']
        phrase='The orange rectangle is a location estimate, which can be wrong. '
        assert old['prompt'].count(phrase)==1
        prompt=old['prompt'].replace(phrase,'')
        calls=folder/f'unmarked_{n}.json'
        if calls.exists():
            reply=read(calls)
        else:
            client.set_trace_context(episode='fixed_image_check',step=n-1,goal_text=old['context']['goal_text'])
            reply=client.chat_json(prompt,images=[('current_observation',client.encode_rgb(rgb)),('numbered_masks',jpeg),('reference_instance',previous)],trace_kind='unmarked_current_frame')
            if not isinstance(reply,dict) or not isinstance(reply.get('objects'),list):
                raise RuntimeError('No valid answer; consult the private receipt')
            calls.write_text(json.dumps(reply))
        selected=lambda r:[o.get('mask_id') for o in r['objects'] if o.get('target_match')=='yes' and type(o.get('mask_id')) is int]
        checks.append((n,masks,image.shape,selected(old['parsed_output']),selected(reply)))
    metrics=[]
    for n,masks,shape,before,after in checks:
        truth=cv2.resize(np.load(folder/f'labels_{n}.npy').astype('uint8'),shape[1::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
        ious={m['mask_id']:round(float(np.logical_and(truth,m['mask']).sum()/max(1,np.logical_or(truth,m['mask']).sum())),4) for m in masks}
        metrics.append(dict(action=n,previous_selected_iou=[ious.get(k) for k in before],unmarked_selected_iou=[ious.get(k) for k in after],
                       best_available=max(ious.values())))
    result=dict(scope='Two preselected archived views. Same pinned VLM and identical original mask overlay, reference image and selection prompt except for removal of the current-frame rectangle and its sentence. Independent single draws; no depth, navigation or report action.',frames=metrics)
    (HERE/'fixed_images.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(metrics))


if __name__=='__main__':
    os.umask(0o077)
    main()
