"""Resolve a narrow disagreement after the frozen native-mask review has returned."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'appearance_surface_20261203'))
from surface_agent import (
    AppearanceSurfaceAgent, apply_surface_verdict, decode, MAX_CORRECTION, MIN_PIXELS,
    REF_LIGHT, PALE_LIGHT, PALE_MEDIAN_C, PALE_UPPER_C)


def _neutral_or_warm(ab):
    # Weak chroma has no dependable hue. Outside this neutral core the yellow-blue
    # coordinate must be positive and at least twice the red-green component.
    # A pink, green or blue cast is not classified as warm just because it is pale.
    a,b=ab.T
    return (np.linalg.norm(ab,axis=1)<=MAX_CORRECTION) | (
        (np.abs(a)<=MAX_CORRECTION) & (b>0) & (b>=2*np.abs(a)))


def consensus_profile(source_bytes,mask,measurement):
    """Post-response check; none of these fields or pixels is sent to a model."""
    unavailable=dict(supports_light_neutral=False,valid=False)
    if not (isinstance(measurement,dict) and measurement.get('mask_valid') and
            measurement.get('measurement_usable') and measurement.get('locally_referenced') and
            measurement.get('light_surface_bin')=='light_low_chroma'):
        return unavailable
    source=decode(source_bytes)
    if (source is None or not isinstance(mask,np.ndarray) or mask.dtype!=bool or
            mask.shape!=source.shape[:2] or np.count_nonzero(mask)!=measurement.get('n_selected') or
            measurement['n_selected']<MIN_PIXELS):
        return unavailable
    lab=cv2.cvtColor(source.astype(np.float32)/255.,cv2.COLOR_BGR2Lab)[mask]
    shift=np.asarray(measurement.get('reference_shift_ab'),float)
    if shift.shape!=(2,) or not np.isfinite(shift).all():return unavailable
    # The stored v2 reference shift is rounded to one decimal unit per coordinate.
    # Keep it within the original bound before measuring the selected pixels again.
    shift*=min(1.,MAX_CORRECTION/max(1.e-6,np.linalg.norm(shift)))
    ab=lab[:,1:]
    corrected=ab-shift
    # Cross the two representations per pixel. Separate quartiles could otherwise
    # pass on different subsets of a multicolored or partly shadowed surface.
    chroma=np.maximum(np.linalg.norm(ab,axis=1),np.linalg.norm(corrected,axis=1))
    p50,p75=np.quantile(chroma,[.5,.75])
    l25,l50=np.quantile(lab[:,0],[.25,.5])
    neutral_fraction=np.mean(_neutral_or_warm(ab)&_neutral_or_warm(corrected))
    good=(l25>=REF_LIGHT and l50>=PALE_LIGHT and p50<=PALE_MEDIAN_C and p75<=PALE_UPPER_C and
          neutral_fraction>=.75)
    return dict(valid=True,supports_light_neutral=bool(good),
                joint_C50=round(float(p50),2),joint_C75=round(float(p75),2),
                L25=round(float(l25),2),L50=round(float(l50),2),joint_neutral_or_warm_fraction=round(float(neutral_fraction),4))


def apply_consensus_verdict(answer,measurement,profile=None):
    before=apply_surface_verdict(answer,measurement)
    reviewed=answer if isinstance(answer,dict) else {}
    isolated_color_conflict=(
        before['verdict']=='REJECT' and reviewed.get('verdict')=='REJECT' and
        reviewed.get('object_type')=='match' and reviewed.get('ownership')=='selected' and
        reviewed.get('category_evidence')=='diagnostic' and bool(str(reviewed.get('visual_cue') or '').strip()) and
        reviewed.get('lighting')=='adequate' and reviewed.get('other_attributes') in ('none','supported') and
        reviewed.get('color_requested') is True and reviewed.get('requested_family')=='broad_light_neutral' and
        reviewed.get('color_relation')=='incompatible' and reviewed.get('surface_finish')=='definitely_different')
    supported=(measurement.get('mask_valid') is True and measurement.get('measurement_usable') is True and
               measurement.get('locally_referenced') is True and measurement.get('light_surface_bin')=='light_low_chroma' and
               isinstance(profile,dict) and profile.get('valid') is True and profile.get('supports_light_neutral') is True)
    override=bool(isolated_color_conflict and supported)
    if not override:return dict(before,consensus_override=False)
    reason=('Selected object and its visible category cues were supported. With a same-frame reference, '
            'most of its original and cast-corrected surface is light neutral or faintly warm; '
            'the color-name disagreement is compatible with the broad requested family.')
    return dict(before,verdict='ACCEPT',reason=reason,previous_reason=before.get('reason'),consensus_override=True)


class AppearanceConsensusAgent(AppearanceSurfaceAgent):
    def _note(self,obs,event,job,**fields):
        # v2 emits this receipt before returning the evidence fields. Hold the
        # receipt within that synchronous review so it records the final advisory.
        if event=='surface_verdict' and getattr(self,'_consensus_receipt',None) is not None:
            self._consensus_receipt.update(fields)
            return
        return super()._note(obs,event,job,**fields)

    def _chat(self,obs,job,kind,prompt,images):
        if kind!='native_cue_appearance':return super()._chat(obs,job,kind,prompt,images)
        self._consensus_receipt={}
        try:
            previous=super()._chat(obs,job,kind,prompt,images)
            receipt=self._consensus_receipt
            if not receipt or not isinstance(previous,dict):return previous
            raw=dict(previous,verdict=receipt['raw'])
            m=receipt['measurement']
            profile=consensus_profile(job['rgb'],self._surface.get(receipt['cid'],{}).get('mask'),m)
            final=apply_consensus_verdict(raw,m,profile)
            super()._note(obs,'surface_verdict',job,**dict(receipt,previous_effective=previous['verdict'],
                          effective=final['verdict'],consensus_override=final['consensus_override'],color_profile=profile))
            return final
        finally:
            self._consensus_receipt=None
