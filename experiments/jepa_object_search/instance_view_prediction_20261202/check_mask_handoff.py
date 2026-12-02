"""Exercise number, point, partial visibility, and contradictory evidence independently."""
import json

import numpy as np

from instance_mask_handoff import parse_choices,refine_independent


class ReplayClient:
    def __init__(self,mask,point):
        self.boxes={'mask':mask,'point':point}
        self.calls=[]

    def result(self,kind):
        self.calls.append(kind)
        box=self.boxes[kind]
        if box is None:return {'candidates':[]}
        return {'candidates':[dict(refined=True,frame_id=8,candidate_id=kind,bbox=(np.array(box)*.518).tolist())]}

    def pick_segment(self,frame,ids):return self.result('mask')
    def prepare_pixels(self,frame,points,normalized):return self.result('point')


def main():
    cue=np.array([300.,300.,500.,500.])
    full=[309,310,496,494]
    wrong=[650,300,820,500]
    partial=[340,350,370,375]
    result={}
    for name,mid,point,box,point_box,label,calls,expected in (
        ('conflicting_off_target_point_preserves_supported_number',1,[740,390],full,None,'yes',['mask'],'native_mask_id'),
        ('missing_point_preserves_supported_number',1,None,full,None,'uncertain',['mask'],'native_mask_id'),
        ('no_number_true_point',None,[375,390],None,full,'yes',['point'],'native_point_prompt'),
        ('wrong_number_true_point',1,[375,390],wrong,full,'yes',['point'],'native_point_prompt'),
        ('wrong_number_and_point_preserve_unconfirmed_hint',1,[699,399],wrong,None,'yes',[],None),
        ('partial_visibility_with_agreeing_point',1,[360,360],partial,None,'uncertain',['mask'],'native_mask_id'),
        ('small_disputed_fragment_does_not_establish_identity',1,[699,399],partial,None,'yes',[],None),
        ('point_prompt_returns_wall',None,[375,390],None,[0,0,1000,1000],'yes',['point'],None),
        ('missing_both_no_synthetic_seed',None,None,None,None,'yes',[],None),
        ('semantic_mismatch_rejected',1,[375,390],full,None,'no',[],None)):
        masks=[] if box is None else [dict(mask_id=1,bbox=box)]
        rows=parse_choices({'objects':[dict(mask_id=mid,point=point,target_match=label)]},masks,cue*.518)
        client=ReplayClient(box,point_box)
        hits,reason=refine_independent(client,8,rows)
        actual=hits[0]['source'] if hits else None
        assert client.calls==calls and actual==expected,(name,client.calls,actual)
        result[name]=actual or reason
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':main()
