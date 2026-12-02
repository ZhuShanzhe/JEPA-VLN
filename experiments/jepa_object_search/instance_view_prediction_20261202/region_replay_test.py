"""Replay exact paid replies using the production mask/point interface and cached native pixel results."""
import hashlib
import importlib
import json
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from cross_category import HERE,ROOT,RAW,DATA,rows,iou
import live_test

sys.modules['instance_agent']=live_test.agent_module
policy_module=importlib.import_module('instance_mask_handoff')
Policy=policy_module.MaskEvidenceAgent
from decision.vlm import VLMDecisionClient
from instance_regions import mark_source
from overlap import counts

OUT=RAW/'independent'


class ReadOnlyPixelClient:
    def __init__(self,i):
        self.frame=i
        self.meta=json.loads((OUT/f'{i}.json').read_bytes())
        self.masks=dict(np.load(OUT/f'{i}.npz'))
        self.stored={}
        self.rgb=cv2.cvtColor(cv2.imread(str(OUT/f'{i}.png')),cv2.COLOR_BGR2RGB)
        self.overlay=(OUT/f'{i}.jpg').read_bytes()

    def candidate(self,name):
        mask=self.masks.get(name)
        if mask is None:return dict(candidates=[])
        y,x=np.where(mask)
        self.stored[name]={'frame_id':self.frame,'mask':mask}
        return dict(candidates=[dict(frame_id=self.frame,candidate_id=name,
                                     bbox=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1],refined=True)])

    def pick_segment(self,frame,ids):
        assert frame==self.frame and len(ids)==1
        return self.candidate('id'+str(ids[0]))

    def prepare_pixels(self,frame,points,normalized):
        assert frame==self.frame and len(points)==1 and normalized
        key=','.join(f'{v:.7f}' for v in points[0])
        assert key in self.meta['seeds'],'unseen point was not actually run through SAM'
        return self.candidate(self.meta['seeds'][key])

    def _request(self,cmd):
        assert cmd['cmd']=='door_candidate_overlap'
        return counts(self.stored,cmd['frame'],cmd['first'],cmd['second']),b''


def replay(cl,goal,roi,answer,previous=None,agent_class=Policy):
    model=VLMDecisionClient(enabled=False)
    model.chat_json=lambda *args,**kwargs:answer
    obs=SimpleNamespace(episode_id='fixed_response_replay',goal_text=goal,step_count=cl.frame)
    selections=agent_class.select_regions(model,obs,cl.rgb,cl.overlay,cl.meta['meta'],np.asarray(roi)*518,previous=previous)
    results,why=agent_class.refine_regions(cl,cl.frame,selections,max_box_area=None)
    copied=[dict(key=r['native']['candidate_id'],source=r.get('source','native_mask_id' if r['native']['candidate_id'].startswith('id') else 'native_point_prompt'),label=r['white'],
                 box=(np.array(r['native']['bbox'])/518).tolist()) for r in results]
    return copied,why


def rate(cl,candidates,mask):
    def mask_iou(m):
        return round(float(np.count_nonzero(m&mask)/max(1,np.count_nonzero(m|mask))),4)
    return [dict(key=r['key'],label=r['label'],source=r['source'],mask_iou=mask_iou(cl.masks[r['key']]))
            for r in candidates]


def evaluate_real():
    old=json.loads((RAW/'known_choices.json').read_bytes())
    forecast_table=json.loads((OUT/'forecast_lookup.json').read_bytes())
    old_measured=json.loads((HERE/'category_pixel_scores.json').read_bytes())
    freeze=json.loads((HERE/'category_freeze.json').read_bytes())
    tests=[]
    for i,g in zip((0,2),old):
        cc=ReadOnlyPixelClient(i);fc=ReadOnlyPixelClient(i+1)
        cat=g['category'];goal={'wall_art':'Find the wall art.','chair':'Find the chairs.'}[cat]
        sc=cc.meta['answers']['original'];future=fc.meta['answers']['original']
        gt_s=np.load(RAW/f"holdout_{g['src']}.npz");gt_d=np.load(RAW/f"holdout_{g['dst']}.npz")
        gt_s=gt_s['semantic']==gt_s['target_id'];gt_d=gt_d['semantic']==gt_d['target_id']
        old_ref=mark_source(cc.rgb,np.array(g['reference'])*518)
        new_sources,r1=replay(cc,goal,g['detector'],sc)
        frozen_futures,r2=replay(fc,goal,g['forecast'],future,previous=old_ref)
        base=dict(category=cat,old_initial=next(q for q in old_measured['pairs'] if q['category']==cat)['reference']['scores'],
                  old_future=next(q for q in old_measured['pairs'] if q['category']==cat)['future']['scores'],
                  fixed_original_inputs=dict(source=rate(cc,new_sources,gt_s),reason=r1,
                         future=rate(fc,frozen_futures,gt_d),future_reason=r2))
        retained=[r for r in new_sources if r['label']=='yes']
        ref=max(retained,key=lambda r:iou(r['box'],g['detector']),default=None)
        # If the source is absent, production must defer; the detector by itself can generate only an unverified hint.
        key=ref['key'] if ref else 'detector'
        lookup=forecast_table[cat][key]
        # Use the original benchmark box at native 384 resolution so this number is directly
        # comparable with the original forecast evaluation, independently of 518-mask resizing.
        annotations={v['frame_id']:v['boxes'] for v in rows(DATA/'frames.jsonl') if v['frame_id'] in (g['src'],g['dst'])}
        inst=max(annotations[g['src']],key=lambda o:iou(g['detector'],np.asarray(o['xyxy'])/384))['instance']
        target_box=np.asarray(next(o['xyxy'] for o in annotations[g['dst']] if o['instance']==inst))/384
        old_iou=iou(g['forecast'],target_box)
        new_iou=iou(lookup['forecast'],target_box)
        updated_ref=mark_source(cc.rgb,np.array(lookup['source_box'])*518)
        now,why=replay(fc,goal,lookup['forecast'],future,previous=updated_ref) if lookup['valid'] else ([], 'invalid_prediction')
        base['fixed_reply_counterfactual']=dict(source_reference=key,production_source_accepted=ref is not None,
             old_forecast_box_iou=round(old_iou,4),updated_forecast_box_iou=round(new_iou,4),
             retained_future_regions=rate(fc,now,gt_d),reason=why,
             input_changed=not(np.allclose(lookup['forecast'],g['forecast'],atol=2e-6) and
                               np.allclose(lookup['source_box'],g['reference'],atol=2e-6)))
        tests.append(base)
    return dict(additional_api_calls=0,selection_sha256=hashlib.sha256((HERE/'category_freeze.json').read_bytes()).hexdigest(),
                policy_sha256=hashlib.sha256((HERE/'instance_mask_handoff.py').read_bytes()).hexdigest(),
                original_source_house_count=len(freeze['pairs']),evaluation='Native pixel mask scores. First block has exactly the original cue boxes, marked reference and unchanged API replies. Recomputed paths retain the old replies even when their input cue/reference would change, so this is not new online evidence. No registration, identity judgment or navigation reporting.',
                pairs=tests)


def evaluate_controls():
    manifest=json.loads((HERE/'region_control_freeze.json').read_bytes())
    out=[]
    for i,p in enumerate(manifest['frames'],4):
        cl=ReadOnlyPixelClient(i)
        native_masks=[m for k,m in cl.masks.items() if k.startswith('id')]
        get_target=OUT/f'{i}_target.npy'
        target_mask=np.load(get_target) if get_target.exists() else None
        best_native_pixels=(max(float(np.count_nonzero(m&target_mask)/max(1,np.count_nonzero(m|target_mask)))
                            for m in native_masks) if target_mask is not None else None)
        if 'unconstructible' in cl.meta['state']:
            frame=next(r for r in rows(DATA/'frames.jsonl') if r['frame_id']==p['frame'])
            det=np.array(p['detector'])/384
            obj=max(frame['boxes'],key=lambda r:iou(det,np.asarray(r['xyxy'])/384),default=None)
            gt=np.asarray(obj['xyxy'])/384 if obj else None
            best_box=max(iou(np.asarray(r['bbox'])/1000,gt) for r in cl.meta['meta']) if obj else None
            out.append(dict(category=p['category'],evaluable=False,frame=p['frame'],reason='Frozen control eligibility not met',
                            detector_annotation_iou=round(iou(det,gt),4) if obj else None,
                            best_available_native_bbox_iou=round(best_box,4) if best_box is not None else None,
                            best_available_native_pixel_iou=round(best_native_pixels,4) if best_native_pixels is not None else None));continue
        gt=cl.meta['state']['assigned_target_box']
        assert target_mask is not None
        trial={}
        for name,reply in cl.meta['answers'].items():
            arms={}
            for arm,cls in [('previous',live_test.InstanceViewAgent),('revised',Policy)]:
                res,why=replay(cl,'Find the '+p['category']+'.',np.array(p['detector'])/384,reply,agent_class=cls)
                rated=[]
                for v in res:
                    mask=cl.masks[v['key']]
                    miou=np.count_nonzero(mask&target_mask)/max(1,np.count_nonzero(mask|target_mask))
                    rated.append(dict(key=v['key'],source=v['source'],bbox_iou=round(iou(v['box'],gt),4),
                                      semantic_mask_iou=round(float(miou),4)))
                arms[arm]=dict(retained=rated,reason=why,correct_region=any(v['bbox_iou']>=.5 for v in rated),
                                correct_pixels=any(v['semantic_mask_iou']>=.5 for v in rated))
            trial[name]=arms
        out.append(dict(category=p['category'],evaluable=True,frame=p['frame'],tests=trial,
                        native_control_best_iou=cl.meta['state']['control_best_native_iou'],
                        best_available_native_pixel_iou=round(best_native_pixels,4)))
    return dict(additional_api_calls=0,controls='Synthetic four-way conflict per held-out physical pose; native automatic/point SAM and real runtime selector. Frozen official source annotation bbox score at IoU >= .5, plus separately replayed semantic pixel IoU after selection.',frames=out)


if __name__=='__main__':
    if sys.argv[1]=='real':
        result=evaluate_real();file='mask_independent_fixed_results.json'
    else:
        result=evaluate_controls();file='mask_independent_control_results.json'
    (HERE/file).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
