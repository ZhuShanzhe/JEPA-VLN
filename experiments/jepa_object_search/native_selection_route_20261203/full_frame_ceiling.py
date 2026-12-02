"""Inspect the full-frame proposals available on the two previously missed, visible views."""
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT/'instance_view_prediction_20261202'
ACTIONS = (241,243)


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def collect():
    sys.path.insert(0,str(ROOT/'door_cue_schedule_20261202'))
    import live_audit
    receipt, = (PREVIOUS/'trials/instance_mask_handoff').glob('*/accepted.json')
    base = ROOT/'mapping_runtime/runs'
    agent = base/read(receipt)['run_id']/'agent'
    mapper = base/read(receipt.parent/'mapper/mapper_process.json')['run']/'mapping'
    sequence=read(receipt.with_name('executed_actions_private.json'))
    bindings={r['step']+1:r['bound_frame'] for r in records(agent/'persistent_revisit.jsonl')
              if r['event']=='instance_forecast_binding' and r['step']+1 in ACTIONS}
    calls={r['context']['step']+1:r for r in records(agent/'vlm_calls.jsonl') if r.get('kind')=='instance_region_review'
           and r.get('ok') and r.get('context',{}).get('step',-1)+1 in ACTIONS}
    reference={r['action']:r for r in read(PREVIOUS/'live_instance_mask_handoff_hint_alignment.json')['actual_review_hints']}
    assert sorted(calls)==sorted(bindings)==list(ACTIONS)
    _,archive,episode=live_audit.evidence('fixed_jepa',live_audit.case(32))
    env,ds,item=live_audit.environment(archive,episode)
    target=int(item.target_object_ids[4])
    out=HERE/'opportunity_private'; out.mkdir(exist_ok=True)
    class Observer(live_audit.RecordedActions):
        def act(self,obs):
            n=int(obs.step_count)+1
            if n in ACTIONS:
                sensors=env.sim.get_sensor_observations()
                truth=np.squeeze(sensors['semantic'])==target
                assert int(truth.sum())==reference[n]['B_pixels']
                fid=bindings[n]
                image=cv2.cvtColor(cv2.imread(str(mapper/'keyframes'/f'frame_{fid:06d}.png')),cv2.COLOR_BGR2RGB)
                shrink=lambda a:cv2.resize(a[...,:3],(48,48),interpolation=cv2.INTER_AREA).astype(float)
                mae=float(np.abs(shrink(image)-shrink(sensors['rgb'])).mean()); assert mae<3
                overlay,=[m for m in calls[n]['images'] if m['label']=='numbered_masks']
                assert hashlib.sha1(Path(overlay['saved_path']).read_bytes()).hexdigest()==overlay['sha1']
                np.savez_compressed(out/f'image_{n}.npz',image=image)
                np.save(out/f'labels_{n}.npy',truth)
                selected=[o['mask_id'] for o in calls[n]['parsed_output']['objects'] if o.get('target_match')=='yes' and type(o.get('mask_id')) is int]
                (out/f'call_{n}.json').write_text(json.dumps(dict(expected_overlay=overlay['sha1'],selected=selected,rgb_mae=mae)))
            return super().act(obs)
    try:
        event,=live_audit.evaluate(env,ds,Observer(sequence+[9]),max_steps=300,threshold=.25,action_protocol='goat',instruction_policy='first',seed=0)['episodes']
        assert [s['action'] for s in event['paper']['steps'][:len(sequence)]]==sequence
    finally:
        env.close()


def score(device):
    import torch
    torch.set_num_threads(3)
    sys.path.insert(0,str(ROOT/'private_sources/MOST-Nav'))
    from mapping.server import MappingServer
    from mapping.sam_backend import SAMRefiner,render_som_overlay
    sam=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'),device=device)
    assert sam.load(),sam.disabled_reason
    out=HERE/'opportunity_private'; report=[]
    for n in ACTIONS:
        image=MappingServer._vggt_frame_grid(np.load(out/f'image_{n}.npz')['image'])
        masks=sam.segment_all(image)
        overlay=render_som_overlay(image,masks)
        saved=read(out/f'call_{n}.json'); matched=hashlib.sha1(overlay).hexdigest()==saved['expected_overlay']
        truth=cv2.resize(np.load(out/f'labels_{n}.npy').astype('uint8'),image.shape[1::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
        def iou(mask):
            return float((mask&truth).sum()/max(1,(mask|truth).sum()))
        values={m['mask_id']:iou(m['mask'].astype(bool)) for m in masks}
        selected=[values[idx] for idx in saved['selected'] if idx in values] if matched else []
        report.append(dict(action=n,native_masks=len(masks),reference_pixels_aligned=True,rgb_mae=round(saved['rgb_mae'],3),
            original_overlay_exact=matched,best_available_pixel_iou=round(max(values.values(),default=0),4),
            previous_prompt_best_selected_id_pixel_iou=round(max(selected),4) if selected else None))
    data=dict(previous_branch='instance_mask_handoff',tested_actions=list(ACTIONS),extra_vlm_calls=0,
        scope='Retrospective full-frame SAM availability. Semantic labels only score completed proposals. Exact overlay hash required to score an ID from the previous prompted answer. Selection on the new navigation trajectory is evaluated separately.',frames=report)
    (HERE/f'full_frame_ceiling_{device}.json').write_text(json.dumps(data,indent=2)+'\n'); print(json.dumps(report))


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='collect':collect()
    else:score(sys.argv[1])
