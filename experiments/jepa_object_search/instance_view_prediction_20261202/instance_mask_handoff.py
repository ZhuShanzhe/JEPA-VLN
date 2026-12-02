"""Keep an upper model's numbered segment and point as independent native SAM evidence."""
import numpy as np

from instance_handoff import BoundInstanceViewAgent, source_support
from instance_regions import select, valid_box
from overlap import same_region


def contains(box, point):
    return (valid_box(box) and point is not None and np.all(point>=box[:2]) and np.all(point<=box[2:]))


def read_point(value):
    try:
        p=np.asarray(value,float)
    except (TypeError,ValueError):
        return None
    return p if p.shape==(2,) and np.isfinite(p).all() and np.all((p>=0)&(p<=1000)) else None


def parse_choices(reply,masks,roi):
    table={r['mask_id']:np.asarray(r['bbox'],float) for r in masks if valid_box(r.get('bbox'))}
    cue=np.clip(np.asarray(roi,float)*1000/518,0,1000)
    records=[]
    if not isinstance(reply,dict) or not isinstance(reply.get('objects'),list) or not valid_box(cue):
        return records
    for proposal in reply['objects'][:2]:
        if not isinstance(proposal,dict) or proposal.get('target_match') not in ('yes','no','uncertain'):
            continue
        point=read_point(proposal.get('point'))
        mid=proposal.get('mask_id')
        mid=mid if type(mid) is int and mid in table else None
        region=table[mid] if mid is not None else None
        in_cue=contains(cue,point)
        consistent=in_cue and contains(region,point)
        mask_supported=False
        if mid is not None:
            ok,_,covered=source_support(cue,region)
            mask_supported=ok and (consistent or covered>=.5)
        # A contradictory point retires neither a spatially corroborated mask nor the cue.
        records.append(dict(mask_id=mid if mask_supported else None,seed=point if in_cue else None,
            cue_box=cue,consistent=bool(consistent),white=proposal['target_match'],
            source='mask_with_independent_cue' if mask_supported else
                   'point_with_independent_cue' if in_cue else 'unresolved',
            original_id=mid,original_point=point))
    return records


class CaptureReply:
    def __init__(self,client):
        self.client=client
        self.reply=None

    def __getattr__(self,name):
        return getattr(self.client,name)

    def chat_json(self,*args,**kwargs):
        self.reply=self.client.chat_json(*args,**kwargs)
        return self.reply


def select_independent(vlm,obs,rgb,overlay,masks,roi,previous=None,hints=(),**options):
    # Reuse the identical prompt and images and make the same single request.
    capture=CaptureReply(vlm)
    select(capture,obs,rgb,overlay,masks,roi,previous=previous,hints=hints,**options)
    return parse_choices(capture.reply,masks,roi)


def refine_independent(client,frame_id,choices,*,max_box_area=None):
    verified=[]
    for choice in choices:
        if choice['white']=='no':
            continue
        for mode in ('native_mask_id','native_point_prompt'):
            mid,point=choice['mask_id'],choice['seed']
            if mode=='native_mask_id':
                if mid is None:continue
                answer=client.pick_segment(frame_id,[mid])
            else:
                if point is None:continue
                answer=client.prepare_pixels(frame_id,[point.tolist()],normalized=True)
            hits=answer.get('candidates',[])
            if len(hits)!=1:continue
            native=hits[0]
            if (native.get('frame_id')!=frame_id or not native.get('refined') or
                    not native.get('candidate_id') or not valid_box(native.get('bbox'))):
                continue
            box=np.asarray(native['bbox'],float)*1000/518
            if max_box_area is not None and np.prod(box[2:]-box[:2])>max_box_area:continue
            ok,_,covered=source_support(choice['cue_box'],box)
            if not ok:continue
            if mode=='native_mask_id' and not (choice['consistent'] or covered>=.5):continue
            if mode=='native_point_prompt' and not contains(box,point):continue
            if not any(same_region(client,frame_id,native,v['native']) for v in verified):
                verified.append(dict(native=native,white=choice['white'],box=box,source=mode))
            break
    return verified,'ok' if verified else 'region_and_point_uncorroborated'


class MaskEvidenceAgent(BoundInstanceViewAgent):
    select_regions=staticmethod(select_independent)
    refine_regions=staticmethod(refine_independent)

    def _metric_frame(self,obs,frame,packet,frames):
        measured=super()._metric_frame(obs,frame,packet,frames)
        group=self._door
        if (measured is not None and not measured[0] and group is not None and group.first is frame
                and frame.selections and not frame.candidates and not getattr(group,'source_disagrees',False)):
            group.source_disagrees=True
            self._deferred_sources.append(dict(frame_id=frame.frame,step=frame.step,box=tuple(frame.roi)))
            self._door_event(obs,'instance_source_deferred',source_frame=int(frame.frame),
                reason='region_and_point_uncorroborated',cue_box=list(frame.roi))
        return measured
