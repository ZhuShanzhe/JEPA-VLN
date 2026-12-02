"""Replay previous GPT replies and native SAM masks through both proposal policies."""
import ast
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'door_disambiguation_20261202'))
from door_perception import choose,make_candidates,parse_door_regions
from overlap import counts,same_region


class RecordedMasks:
    def __init__(self,step,stored,answers):
        self.step=step
        self.masks=stored
        self.answers=answers
        self.store={}

    def hit(self,key):
        m=self.masks[key]
        y,x=np.where(m)
        self.store[key]=dict(frame_id=self.step,mask=m)
        return dict(candidates=[dict(candidate_id=key,frame_id=self.step,refined=True,
                                     bbox=[x.min(),y.min(),x.max()+1,y.max()+1])])

    def pick_segment(self,frame,ids):
        assert frame==self.step
        return self.hit(f'{frame}_mask_{ids[0]}')

    def prepare_pixels(self,frame,points,normalized):
        assert normalized and frame==self.step
        for i,r in enumerate(self.answers['doors']):
            if np.allclose(points[0],r['point']):
                return self.hit(f'{frame}_point_{i}')
        raise ValueError('unrecorded seed')

    def _request(self,cmd):
        return counts(self.store,cmd['frame'],cmd['first'],cmd['second']),b''


class RecordedReply:
    def __init__(self,output):
        self.output=output

    def encode_rgb(self,img):
        return b''

    def set_trace_context(self,**kwargs):
        pass

    def chat_json(self,prompt,**kwargs):
        return self.output


def main():
    from types import SimpleNamespace
    prev=ROOT/'door_confidence_20261202'
    trace=json.loads((prev/'proposal_trace_private.json').read_bytes())
    matches=json.loads((prev/'proposal_mask_matches.json').read_bytes())
    receipt,=(prev/'trials/confidence_tiers').glob('*/accepted.json')
    rid=json.loads(receipt.read_bytes())['run_id']
    calls=[json.loads(l) for l in (ROOT/'mapping_runtime/runs'/rid/'agent/vlm_calls.jsonl').read_bytes().splitlines()]
    result={}
    with np.load(prev/'proposal_masks_private.npz') as array:
        for call in calls:
            if call['kind']!='door_instance_split':
                continue
            n=call['context']['step']+1
            if n not in (23,30):
                continue
            rows=[]
            for k in array:
                if k.startswith(f'{n}_mask_'):
                    y,x=np.where(array[k])
                    box=np.array([x.min(),y.min(),x.max()+1,y.max()+1])*1000/518
                    rows.append(dict(mask_id=int(k.split('_')[-1]),bbox=box,centroid=np.array([x.mean(),y.mean()])*1000/518))
            t=trace[str(n)]
            if 'roi' in t:
                roi=np.asarray(t['roi'])*518/1000
            else:
                # The archived detail crop clips at the image border; use the exact
                # orange rectangle from the saved prompt image, including clipped sides.
                import cv2
                img=next(i for i in call['images'] if i['label']=='current_observation')
                rgb=cv2.cvtColor(cv2.imread(img['saved_path']),cv2.COLOR_BGR2RGB).astype(float)
                color=np.array([255,160,0])
                yy,xx=np.where(np.linalg.norm(rgb-color,axis=2)<70)
                vx=np.flatnonzero(np.bincount(xx,minlength=rgb.shape[1])>rgb.shape[0]*.17)
                vy=np.flatnonzero(np.bincount(yy,minlength=rgb.shape[0])>rgb.shape[1]*.15)
                if len(vx)<1 or len(vy)<1:
                    raise ValueError('saved ROI rectangle unavailable')
                lo,hi=vx.min(),vx.max()
                top,bot=vy.min(),vy.max()
                extent=ast.literal_eval(re.search(r'detail crop covers (\[[^\]]+\])',call['prompt']).group(1))
                if extent[0]==0 and hi-lo<4:lo=0
                if extent[1]==0 and bot-top<4:top=0
                if extent[3]==1000 and bot-top<4:bot=rgb.shape[0]-1
                roi=np.array([lo/rgb.shape[1],top/rgb.shape[0],hi/rgb.shape[1],bot/rgb.shape[0]])*518
            obs=SimpleNamespace(goal_text='Find exactly three white doors.',step_count=n-1,episode_id='offline')
            outcomes={}
            for label,fixed in [('previous',False),('corrected',True)]:
                client=RecordedMasks(n,array,call['parsed_output'])
                selections=choose(RecordedReply(call['parsed_output']),obs,np.zeros((518,518,3),np.uint8),b'',rows,roi,
                                  max_box_area=None,full_image=fixed)
                kept,reason=make_candidates(client,n,selections,max_box_area=None,same_region=same_region if fixed else None)
                ious=[matches[r['native']['candidate_id']]['iou'] for r in kept]
                outcomes[label]=dict(count=len(ious),best_target_iou=max(ious,default=0),reason=reason)
                if fixed:
                    positive=next(r['native'] for r in kept if matches[r['native']['candidate_id']]['iou']>.9)
                    assert same_region(client,n,positive,dict(positive))
                    alias=dict(positive,candidate_id='alias')
                    client.store['alias']=client.store[positive['candidate_id']]
                    assert same_region(client,n,positive,alias)
            assert outcomes['previous']['best_target_iou']==0 and outcomes['corrected']['best_target_iou']>.9
            result[str(n)]=outcomes
    assert set(result)=={'23','30'}
    bounds=[0,0,180,300]
    outside=dict(box=np.array([650,100,950,800]),center=np.array([800,450]))
    masks={1:outside,2:outside}
    for flag in ('uncertain','no'):
        assert not parse_door_regions(dict(doors=[dict(mask_id=1,point=[750,450],white=flag)]),
                                      masks,bounds,local_ids=set())
    alternatives=[dict(mask_id=i,point=[750+i,450],white='yes') for i in (1,2)]
    assert len(parse_door_regions(dict(doors=alternatives),masks,bounds,local_ids=set()))==1
    assert not counts({},9,'unresolved','second')['available']
    (HERE/'frame_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
