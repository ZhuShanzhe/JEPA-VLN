"""Use only native SAM pixels for an advisory surface/appearance review."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'appearance_tolerance_20261203'))
from tolerance_agent import APPEARANCE_POLICY, AppearanceToleranceAgent, apply_appearance_verdict, build_appearance_review
from color_hold_agent import NativeColorHoldAgent, VLMDecisionClient, decode, encode
from surface_mapper import extent,unpack


# Fixed engineering bins in CIE Lab (D65, perceptual units). They describe the
# observed raster and can condition an advisory decision; they do not establish
# a material's reflectance or the scene illuminant.
MIN_PIXELS=64
REF_MIN=32
REF_LIGHT=55
REF_CHROMA=16
MAX_CORRECTION=8
PALE_LIGHT=65
PALE_MEDIAN_C=22
PALE_UPPER_C=30
SATURATED_MEDIAN_C=35
SATURATED_LOWER_C=25

SURFACE_RULE=(
    'Verify which surface the SAM selection actually owns. In the left isolated pane all pixels '
    'outside the native mask are gray; in the right complement pane exactly the selected pixels '
    'are gray. This gray is a display background. Both use the same crop and scale. Identify '
    'a target-specific visible part, texture, boundary, or coherent extent within/on the edge of '
    'the left selection. If the requested object is visible only in the right-hand complement '
    'or next to the selected surface, reject that candidate. A large rectangular plain surface '
    'alone is weak evidence for a functional object: seek attached features or a complete boundary '
    'that belongs to this surface, otherwise use UNCERTAIN. Shared color alone is never enough. '
    'If the instruction names a broad light neutral color, near-neutral ivory, off-white and '
    'barely warm cream may be compatible when the selected surface is light and low in chroma. '
    'Do not apply this allowance to an explicitly exact shade, an explicitly excluded shade, a '
    'persistently distinct beige/yellow/colored finish or strong chroma. If the exposure or '
    'lighting makes the surface undecidable use UNCERTAIN. Nearby pale pixels can suggest a '
    'mild shared cast but are not calibrated light references. Use local measurements only as '
    'support for your image judgment. For other colors judge the requested everyday family '
    'against the selected surface. A measurement cannot by itself identify the object or grant a report.'
)


def stats(image,mask,rect):
    h,w=image.shape[:2]
    lab=cv2.cvtColor(image.astype(np.float32)/255,cv2.COLOR_BGR2Lab)
    values=lab[mask]
    chroma=np.linalg.norm(values[:,1:],axis=1)
    x,y,X,Y=rect
    ring=np.zeros((h,w),bool);ring[y:Y,x:X]=True
    ring &= ~mask
    surrounding=lab[ring]
    reference=surrounding[(surrounding[:,0]>=REF_LIGHT)&(surrounding[:,0]<=96)&
                          (np.linalg.norm(surrounding[:,1:],axis=1)<=REF_CHROMA)]
    enough=len(reference)>=max(REF_MIN,.05*len(surrounding))
    shift=np.median(reference[:,1:],axis=0) if enough else np.zeros(2)
    shift*=min(1,MAX_CORRECTION/max(float(np.linalg.norm(shift)),1e-6))
    corrected=np.linalg.norm(values[:,1:]-shift,axis=1)
    l=float(np.median(values[:,0]));c=float(np.median(chroma))
    bright_dark=float(np.mean((values[:,0]<12)|(values[:,0]>98)))
    measurable=len(values)>=MIN_PIXELS and bright_dark<.65
    flag='unreliable_exposure_or_support'
    if measurable:
        if c>=SATURATED_MEDIAN_C and np.quantile(chroma,.25)>=SATURATED_LOWER_C:flag='strong_chroma'
        elif (l>=PALE_LIGHT and c<=PALE_MEDIAN_C+MAX_CORRECTION and
              np.median(corrected)<=PALE_MEDIAN_C and np.quantile(corrected,.75)<=PALE_UPPER_C):
            flag='light_low_chroma'
        else:flag='no_light_neutral_support'
    def rounded(a):return [round(float(v),1) for v in a]
    return dict(mask_valid=True,n_selected=int(mask.sum()),raw_Lab_median=rounded(np.median(values,axis=0)),
                chroma_quartiles=rounded(np.quantile(chroma,[.25,.5,.75])),
                corrected_chroma_quartiles=rounded(np.quantile(corrected,[.25,.5,.75])),
                ring_Lab_median=rounded(np.median(surrounding,axis=0)) if len(surrounding) else None,
                locally_referenced=bool(enough),reference_shift_ab=rounded(shift),extreme_exposure_fraction=round(bright_dark,3),
                measurement_usable=bool(measurable),light_surface_bin=flag)


def panel_pair(image,mask,rect):
    x,y,X,Y=rect
    crop=image[y:Y,x:X];m=mask[y:Y,x:X]
    left=crop.copy();left[~m]=127
    right=crop.copy();right[m]=127
    separator=np.full((crop.shape[0],4,3),25,np.uint8)
    return encode(np.concatenate([left,separator,right],axis=1))


def build_surface_review(source_bytes,bbox,goal,cid,goal_index=None,native_panel=None,mask=None):
    prompt,imgs,rect=build_appearance_review(source_bytes,bbox,goal,cid,goal_index,native_panel)
    im=decode(source_bytes)
    valid=isinstance(mask,np.ndarray) and mask.dtype==bool and mask.shape==im.shape[:2] and np.array_equal(extent(mask),bbox)
    measurement={'mask_valid':False,'measurement_usable':False,'light_surface_bin':'unverified_mask'}
    if valid:
        measurement=stats(im,mask,rect)
        # Keep the full frame and untinted crop. The exact selection replaces the
        # grayscale JPEG locator; all three labels fit the native image budget plus a goal.
        imgs=[*imgs[:2],('selected_left_complement_right',panel_pair(im,mask,rect))]
    prefix=prompt.split(' Return one JSON object with these fields:')[0]
    prompt=(prefix+' '+SURFACE_RULE+' Source measurements: '+json.dumps(measurement,sort_keys=True)+'. '
            'Return JSON with object_type (match/other/uncertain), ownership (selected/adjacent_only/uncertain), '
            'category_evidence (diagnostic/insufficient), visual_cue (briefly name the feature inside or on the selection), '
            'color_requested (boolean), color_relation (match/compatible_shade/incompatible/uncertain/unconstrained), '
            'requested_family (broad_light_neutral/other/exact_or_exclusion/none), '
            'surface_finish (near_neutral/pale_warm_boundary/definitely_different/unclear/other), '
            'lighting (adequate/ambiguous) for the selected surface, '
            'other_attributes (supported/contradicted/uncertain/none), verdict (ACCEPT/REJECT/UNCERTAIN) and reason. '
            'Reserve definitely_different for a clearly contrasting actual surface finish. If no bound native mask '
            'is available, state that ownership is uncertain.')
    return prompt,imgs,rect,measurement


def apply_surface_verdict(answer,measurement):
    result=apply_appearance_verdict(answer)
    r=result
    valid=measurement.get('mask_valid')
    ownership=r.get('ownership')
    family=r.get('requested_family')
    finish=r.get('surface_finish')
    flag=measurement.get('light_surface_bin')
    if not valid:
        verdict='UNCERTAIN'
    elif r.get('object_type')=='other' or ownership=='adjacent_only' or r.get('other_attributes')=='contradicted':
        verdict='REJECT'
    elif (ownership!='selected' or r.get('object_type')!='match' or r.get('category_evidence')!='diagnostic'
          or not str(r.get('visual_cue') or '').strip()):
        verdict='UNCERTAIN'
    elif r.get('color_requested') is True and (family not in ('broad_light_neutral','other','exact_or_exclusion')
                                                or not measurement.get('measurement_usable') or r.get('lighting')!='adequate'):
        verdict='UNCERTAIN'
    elif family=='broad_light_neutral' and r.get('color_requested') is True:
        if finish=='definitely_different':
            verdict='REJECT'
        elif flag=='strong_chroma':
            verdict='REJECT' if r.get('color_relation')=='incompatible' else 'UNCERTAIN'
        elif (flag=='light_low_chroma' and finish in ('near_neutral','pale_warm_boundary') and
              r.get('other_attributes') in ('supported','none') and
              r.get('color_relation') in ('match','compatible_shade','uncertain','incompatible')):
            # Broad-word tolerance applies only when the reviewer explicitly sees a near-neutral
            # finish, the pixels support it and neither category nor other constraints are ambiguous.
            verdict='ACCEPT'
        elif finish in ('near_neutral','pale_warm_boundary','unclear') or r['verdict']=='ACCEPT':
            verdict='UNCERTAIN'
        else:verdict=r['verdict']
    elif family=='exact_or_exclusion' and r.get('color_relation')=='compatible_shade':
        verdict='UNCERTAIN'
    else:verdict=r['verdict']
    return dict(result,verdict=verdict)


class AppearanceSurfaceAgent(AppearanceToleranceAgent):
    def _init_cues(self):
        super()._init_cues()
        if getattr(self,'_surface_session',None) is not self._proposal_queue:
            self._surface_session=self._proposal_queue
            self._surface={}

    def _register_picked_candidates(self,resp,query,goal_index):
        self._init_cues()
        out=super()._register_picked_candidates(resp,query,goal_index)
        proposed={p['candidate_id'] for p in out.get('proposals',[])}
        fid=out.get('frame_id')
        panels=dict(out.get('_tool_images') or [])
        for r in resp.get('candidates',[]):
            cid=r.get('candidate_id')
            if cid not in proposed or r.get('frame_id')!=fid:continue
            mask=unpack(r)
            if mask is None:continue
            raw=self._cue_frames.get(fid,{}).get('rgb')
            if raw is None:
                meta,raw=self.client.get_frame_image(fid)
                if not meta.get('found') or meta.get('frame_id',fid)!=fid:continue
            if not raw:continue
            _,images,_,measure=build_surface_review(raw,r['bbox'],query,cid,goal_index,mask=mask)
            if not measure['mask_valid']:continue
            twin=images[-1][1]
            self._surface[cid]=dict(fid=fid,mask=mask,raw_hash=hashlib.sha256(raw).hexdigest(),
                                    mid=r['mask_id'],pair=twin,measurement=measure)
            panels['proposal_'+cid]=twin
        if panels:out['_tool_images']=list(panels.items())
        if any(cid in self._surface for cid in proposed):
            out['next']=('Review each native candidate separately. When its panel has two views the LEFT shows '
                         'only selected pixels in their real colors; the RIGHT shows neighboring pixels only. '
                         'Use the full frame for orientation, then choose your native verdict.')
        return out

    def _chat(self,obs,job,kind,prompt,images):
        if kind!='native_cue_appearance':return super()._chat(obs,job,kind,prompt,images)
        cid=job['cids'][0]
        row=self._proposal_queue[cid]
        binding=self._surface.get(cid,{})
        raw=job['rgb']
        bound=binding.get('fid')==job['fid'] and binding.get('raw_hash')==hashlib.sha256(raw).hexdigest()
        goals=[v for v in images if v[0].startswith('goal_image_')]
        previous_locator=next((v[1] for v in images if v[0]=='shape_locator_grayscale'),None)
        prompt,requests,rect,m=build_surface_review(raw,row['bbox'],job['goal'],cid,row.get('goal_index'),
                                                    previous_locator,mask=binding.get('mask') if bound else None)
        requests.extend(goals)
        if len(VLMDecisionClient._image_parts(requests))!=len(requests):return None
        answer=NativeColorHoldAgent._chat(self,obs,job,kind,prompt,requests)
        if not isinstance(answer,dict) or not any(k in answer for k in ('object_type','verdict','ownership')):return answer
        effective=apply_surface_verdict(answer,m)
        self._note(obs,'surface_verdict',job,cid=cid,mask_id=binding.get('mid'),raw=answer.get('verdict'),
            effective=effective['verdict'],ownership=answer.get('ownership'),color_relation=answer.get('color_relation'),
            category_evidence=answer.get('category_evidence'),requested_family=answer.get('requested_family'),
            surface_finish=answer.get('surface_finish'),measurement=m,evidence_hashes={k:hashlib.sha256(v).hexdigest() for k,v in requests})
        return effective

    def _build_decider_input(self,observation,local_map=False):
        state,raster=super()._build_decider_input(observation,local_map=local_map)
        state=dict(state,surface_evidence_policy=SURFACE_RULE)
        for i,(label,raw) in enumerate(self._pending_decision_images):
            if label.startswith('original_color_') and label[len('original_color_'):] in self._surface:
                self._pending_decision_images[i]=(label,self._surface[label[len('original_color_'):]]['pair'])
        return state,raster

    def _decider_next(self,observation,event,images=None,state_fn=None):
        def enriched():
            val=state_fn()
            if isinstance(val,tuple):return dict(val[0],surface_evidence_policy=SURFACE_RULE),val[1]
            return dict(val,surface_evidence_policy=SURFACE_RULE)
        return super()._decider_next(observation,event,images=images,state_fn=enriched if state_fn is not None else None)
