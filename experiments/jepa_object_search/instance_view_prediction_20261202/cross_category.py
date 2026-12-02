"""Two preselected unseen-house image pairs, four total paid region-selection draws."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/'jepa_reid_v21/data'
RAW=HERE/'category_private'
MANIFEST=HERE/'category_freeze.json'


def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    frames=rows(DATA/'frames.jsonl')
    detpath=ROOT/'jepa_reid_v21/detector/predictions.jsonl'
    detections={r['frame_id']:r['boxes'] for r in rows(detpath)}
    valid=defaultdict(dict)
    for r in frames:
        if r['split']=='test':
            valid[(r['category'],r['house'],r['sequence'])][r['view']]=r['frame_id']
    selected=[]
    used=set()
    for cat in ('wall_art','chair'):
        for (label,h,seq),views in sorted(valid.items()):
            if cat!=label or h in used or not {0,1}<=views.keys():continue
            proposals=detections[views[0]]
            if not proposals:continue
            src=max(proposals,key=lambda p:p['score'])
            selected.append(dict(category=cat,house=h,source=views[0],future=views[1],
                                 source_detector_box=src['xyxy'],confidence=src['score']))
            used.add(h)
            break
    assert len(selected)==2
    protocol=dict(selection='For wall_art then chair: first lexicographic unseen-house sequence with distinct house and source detection. Views 0 to 1, highest source detector confidence. No future detections, annotations, replies or performance considered.',
        inference='Use source detector and RGBD, commanded future pose, no future RGB before prediction. Review first and second images once per pair. Reference selection uses the yes region with greatest positive overlap with detector; if none positively overlaps, keep detector cue and label fallback. Output alternatives are never picked by evaluation labels.',
        scoring='After all choices, match source detector to annotated instance by highest source IoU >= .5, then evaluate that exact instance in second image. Report separate original forecast, selected reference, and yes proposals. Do not report official navigation completion.',
        files=dict(source_frames_sha256=fingerprint(DATA/'frames.jsonl'),detector_sha256=fingerprint(detpath),
                   weights_sha256=fingerprint(HERE/'view_location.pt')),pairs=selected)
    if MANIFEST.exists():
        assert json.loads(MANIFEST.read_bytes())==protocol
    else:MANIFEST.write_text(json.dumps(protocol,indent=2)+'\n')


def iou(a,b):
    a,b=np.asarray(a),np.asarray(b)
    intersection=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(intersection/max(1e-12,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-intersection))


def run():
    import torch,cv2
    from PIL import Image
    for p in ('door_cue_schedule_20261202','door_mask_candidates_20261202','door_disambiguation_20261202',
              'jepa_reid_v20/model','jepa_reid_v21/model','private_sources/MOST-Nav'):
        sys.path.insert(0,str(ROOT/p))
    from paired_native_split import PixelClient,mapper
    from source_evidence import read_source
    from door_perception import make_candidates
    from overlap import same_region
    from mapping.sam_backend import SAMRefiner
    from decision.vlm import VLMDecisionClient
    from encode_proposals import support,evidence_image
    from reid_model import Encoder,preprocess,mask_context
    from prediction import ViewLocationPredictor
    from instance_regions import select,mark_source
    torch.set_num_threads(4)
    RAW.mkdir(exist_ok=True)
    manifest=json.loads(MANIFEST.read_bytes())
    assert manifest['files']['weights_sha256']==fingerprint(HERE/'view_location.pt')
    raw=rows(DATA/'frames.jsonl')
    frames={r['frame_id']:{k:r[k] for k in ['frame_id','rgb','K','T_world_from_camera','depth']} for r in raw}
    del raw
    sam=SAMRefiner(ckpt=str(ROOT/'mapping_runtime/weights/sam_vit_h_4b8939.pth'),device='cpu')
    assert sam.load(),sam.disabled_reason
    server=mapper(sam,RAW)
    (RAW/'keyframes').mkdir(exist_ok=True)
    model=VLMDecisionClient.from_env()
    assert model.model=='gpt-4o-2024-11-20' and model.enabled
    model.set_trace_path(str(RAW/'region_trace.jsonl'))
    encoder=Encoder(ROOT).base.eval()
    predictor=ViewLocationPredictor()

    def review(obs,r,n,roi,ref=None):
        im=Image.open(DATA/r['rgb']).convert('RGB')
        path=RAW/'keyframes'/f'frame_{n}.png'
        im.save(path)
        server._keyframe_files[n]=str(path)
        cl=PixelClient(server,n)
        rgb=read_source(cl,n)
        meta,overlay=server.som_segment(n)
        assert rgb is not None and len(meta['masks']) and overlay
        receipt=RAW/f'call_{n}.json'
        sent=RAW/f'sent_{n}'
        send=model.chat_json
        def once(prompt,**kwargs):
            if receipt.is_file():return json.loads(receipt.read_bytes())
            # A transport failure still consumes one of the four permitted calls.
            with sent.open('x') as f:f.write('dispatched')
            parsed=send(prompt,**kwargs)
            receipt.write_text(json.dumps(parsed))
            return parsed
        with patch.object(model,'chat_json',once):
            sel=select(model,obs,rgb,overlay,meta['masks'],np.asarray(roi)*518,previous=ref)
        cand,reason=make_candidates(cl,n,sel,max_box_area=None,same_region=same_region)
        got=[]
        for entry in cand:
            mask=cl.stored[entry['native']['candidate_id']]['mask']
            name=f"{n}_{entry['native']['candidate_id']}"
            np.save(RAW/(name+'.npy'),mask)
            got.append(dict(box=(np.asarray(entry['native']['bbox'])/518).tolist(),label=entry['white'],
                            mask_file=name+'.npy'))
        return rgb,got,reason

    output=[]
    for index,p in enumerate(manifest['pairs']):
        src,dst=frames[p['source']],frames[p['future']]
        cat=p['category'];goal={'wall_art':'Find the wall art.','chair':'Find the chairs.'}[cat]
        obs=SimpleNamespace(goal_text=goal,step_count=0,episode_id=f'cross_category_{cat}')
        det=np.array(p['source_detector_box'])/384
        rgb,first,why=review(obs,src,index*2,det)
        yes=[g for g in first if g['label']=='yes' and iou(g['box'],det)>0]
        refer=np.asarray(max(yes,key=lambda g:iou(g['box'],det))['box'] if yes else det)
        original=np.asarray(Image.open(DATA/src['rgb']).convert('RGB'))
        crop,_=evidence_image(original,refer*384,mask_context,preprocess)
        with torch.no_grad():
            cls=encoder.forward_features(crop[None])['x_norm_clstoken'][0]
        K=np.array(src['K']);Ts=np.array(src['T_world_from_camera']);Td=np.array(dst['T_world_from_camera'])
        world=support(np.load(DATA/src['depth']),refer*384,K,Ts)
        assert world is not None
        def view(T):
            return (T[:3,:3].T@(world-T[:3,3]))*[1,-1,1]
        yaw=lambda T:np.arctan2(T[2,2],T[0,2])
        loc=predictor.predict_batch(cls,refer,view(Ts),view(Td)[None],yaw(Td)-yaw(Ts),np.diag(K)[:2]/384)
        target=loc['boxes'][0]
        assert loc['valid'][0]
        obs.step_count=1
        _,second,why2=review(obs,dst,index*2+1,target,mark_source(rgb,refer*518))
        output.append(dict(category=cat,src=src['frame_id'],dst=dst['frame_id'],anchor_fallback=not bool(yes),
            detector=det.tolist(),reference=refer.tolist(),forecast=target.tolist(),
            projection=loc['projection_boxes'][0].tolist(),source_choices=first,source_refinement=why,
            future_choices=second,future_refinement=why2))
    (RAW/'known_choices.json').write_text(json.dumps(output))
    # Labels are first exposed to scoring code after four decisions have finished.
    ann={r['frame_id']:r['boxes'] for r in rows(DATA/'frames.jsonl')}
    final=[]
    for item in output:
        src=ann[item['src']]
        obj=max(src,key=lambda a:iou(item['detector'],np.array(a['xyxy'])/384),default=None)
        srcgt=np.asarray(obj['xyxy'])/384 if obj else None
        match=iou(item['detector'],srcgt) if obj else 0.
        target=next((a for a in ann[item['dst']] if obj and a['instance']==obj['instance']),None) if match>=.5 else None
        dstgt=np.asarray(target['xyxy'])/384 if target else None
        def rate(choices,gt):
            return [dict(label=c['label'],box_iou=round(iou(c['box'],gt),4) if gt is not None else None) for c in choices]
        final.append(dict(category=item['category'],source=item['src'],future=item['dst'],
            source_detector_iou=round(match,4),reference_fallback=item['anchor_fallback'],
            reference_box_iou=round(iou(item['reference'],srcgt),4) if srcgt is not None else None,
            source_choices=rate(item['source_choices'],srcgt),
            same_instance_present=target is not None,
            predicted_future_box_iou=round(iou(item['forecast'],dstgt),4) if target else None,
            geometry_future_box_iou=round(iou(item['projection'],dstgt),4) if target else None,
            future_choices=rate(item['future_choices'],dstgt),source_refinement=item['source_refinement'],
            future_refinement=item['future_refinement']))
    result=dict(manifest_sha256=fingerprint(MANIFEST),calls=len(list(RAW.glob('sent_*'))),
                valid_responses=sum(isinstance(json.loads(q.read_bytes()),dict) for q in RAW.glob('call_*.json')),
                model=model.model,protocol='Two fixed pairs; GT bbox IoU; reference fallback explicitly marked; no navigation and no report.',pairs=final)
    (HERE/'cross_category_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    {'freeze':freeze,'run':run}[sys.argv[1]]()
