"""A broad frame-spanning crop may describe the wall or room. It cannot localize a semantic contradiction."""
import numpy as np
from claim_visual import VisualClaimVerifier,weak_shape


def eligible_conflict(box):
    if not weak_shape(box):return False
    size=(np.asarray(box,float)[2:]-np.asarray(box,float)[:2])/518.
    return max(size)<=.70 and np.prod(size)<=.15 and min(size)>=.04


class LocalizedVisualVerifier(VisualClaimVerifier):
    def source_trigger(self,rgb,box,label):
        return False if not eligible_conflict(box) else super().source_trigger(rgb,box,label)
