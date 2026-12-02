"""Re-run native SAM on archived RGBs and score isolated alternatives in simulation."""
import ast
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TMP=HERE/'proposal_masks_private.npz'


def segment():
    sys.path.insert(0,str(ROOT/'private_sources/MOST-Nav'))
    from mapping.sam_backend import SAMRefiner
    receipt,=(HERE/'trials/confidence_tiers').glob('*/accepted.json')
    mapper=json.loads((receipt.parent/'mapper/mapper_process.json').read_bytes())['run']
    agent=json.loads(receipt.read_bytes())['run_id']
    base=ROOT/'mapping_runtime/runs'
    calls=[json.loads(s) for s in (base/agent/'agent/vlm_calls.jsonl').read_bytes().splitlines()]
    calls=[c for c in calls if c['kind']=='door_instance_split']
    diagnostics=base/mapper/'mapping/diagnostics'
    q,=diagnostics.glob('*queries.jsonl')
    queries=[json.loads(s) for s in q.read_bytes().splitlines()]
    captured=[q for q in queries if q['cmd']=='som_segment']
    assert len(captured)==len(calls)
    native=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'))
    assert native.load(),native.disabled_reason
    masks={}
    for call,record in zip(calls,captured):
        step=call['context']['step']+1
        if step not in (23,30):
            continue
        assert record['source']=='keyframe_file' and not record['cached']
        rgb=np.array(Image.open(base/mapper/'mapping/keyframes'/('frame_%06d.png'%record['frame_id'])).convert('RGB'))
        assert rgb.shape[0]==rgb.shape[1]
        rgb=np.ascontiguousarray(np.array(Image.fromarray(rgb).resize((518,518),Image.Resampling.BICUBIC)))
        proposal=native.segment_all(rgb)
        assert len(proposal)==record['num_masks']
        allowed=dict(ast.literal_eval(re.search(r'coordinates: (\[.*?\])\. The detail',call['prompt']).group(1)))
        for row in proposal:
            key=row['mask_id']
            if key in allowed:
                predicted=np.array(row['bbox'])*1000/518
                assert np.max(abs(predicted-np.array(allowed[key])))<=1.1,(step,key,predicted,allowed[key])
            masks[f'{step}_mask_{key}']=row['mask'].astype('uint8')
        for i,ans in enumerate(call['parsed_output']['doors']):
            xy=np.array(ans['point'])*518/1000
            hit=native.segment_at_point(rgb,tuple(xy),cache_key=str(step))
            if hit is not None:
                masks[f'{step}_point_{i}']=hit['mask'].astype('uint8')
    np.savez_compressed(TMP,**masks)


def assess():
    sys.path.insert(0,str(ROOT/'door_positive_report_20261202'))
    from replay_positive import case,evidence,environment,_reset_environment,_env_action,HabitatSimActions
    from summary_closed import run_data
    run,_=run_data(HERE/'trials/confidence_tiers')
    _,archive,ep=evidence('fixed_jepa',case(32))
    env,ds,item=environment(archive,ep)
    result={}
    try:
        _reset_environment(env,item,ds)
        with np.load(TMP) as arrays:
            for t,action in enumerate(ep['paper']['steps'][:run['cut']]+run['events']):
                n=t+1
                if n in (23,30):
                    raw=np.squeeze(env.sim.get_sensor_observations()['semantic'])
                    truth=cv2.resize(np.isin(raw,list(map(int,item.target_object_ids))).astype(np.uint8),(518,518),interpolation=cv2.INTER_NEAREST).astype(bool)
                    for k in arrays:
                        if not k.startswith(f'{n}_'):
                            continue
                        m=arrays[k].astype(bool)
                        inter=int((m&truth).sum())
                        result[k]=dict(purity=round(inter/max(1,int(m.sum())),4),
                                       coverage=round(inter/max(1,int(truth.sum())),4),
                                       iou=round(inter/max(1,int((m|truth).sum())),4))
                a=action['action']
                if a in (1,2,3):
                    env.sim.get_agent(0).act(getattr(HabitatSimActions,_env_action(a)))
                elif a in (4,5):
                    env.task.actions[_env_action(a)].step(task=env.task)
                if n==30:
                    break
    finally:
        env.close()
    (HERE/'proposal_mask_matches.json').write_text(json.dumps(result,indent=2)+'\n')
    for n in (23,30):
        print(n,sorted(((k,v) for k,v in result.items() if k.startswith(f'{n}_')),key=lambda x:-x[1]['iou'])[:4])
    for k in ('23_mask_23','23_point_1','30_mask_1','30_mask_22','30_point_0'):
        print(k,result.get(k))


if __name__=='__main__':
    {'segment':segment,'assess':assess}[sys.argv[1]]()
