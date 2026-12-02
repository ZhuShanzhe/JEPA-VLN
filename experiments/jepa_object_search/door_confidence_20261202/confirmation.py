"""Bounded, independent-view confirmation for one provisional identity."""
import math
from dataclasses import dataclass


METHODS=('max','fresh_max','mean','top2_mean','min2')
MIN_YAW_RAD=math.pi/9
MIN_MOVE_M=.30
MAX_TRACK_GAP_M=.8


@dataclass(frozen=True)
class Thresholds:
    low: float
    high: float
    confirm: float
    method: str
    max_reviews: int=3

    def __post_init__(self):
        if (not 0 <= self.low < self.high <= 1 or not 0 <= self.confirm <= 1
                or self.method not in METHODS or not 1 <= self.max_reviews <= 3):
            raise ValueError('invalid tier calibration')

    def band(self,score):
        if not math.isfinite(score) or score < self.low:
            return 'low'
        return 'high' if score >= self.high else 'middle'


def aggregate(method,scores):
    if method=='mean':
        return sum(scores)/len(scores)
    if method=='max':
        return max(scores)
    if method=='fresh_max':
        return max(scores[1:])
    a,b=sorted(scores,reverse=True)[:2]
    return (a+b)/2 if method=='top2_mean' else b


class Review:
    def __init__(self,thresholds,first):
        if thresholds.band(first)!='middle':
            raise ValueError('review requires a medium-confidence first observation')
        self.thresholds=thresholds
        self.scores=[float(first)]
        self.attempts=0
        self.finished=False

    def observe(self,score):
        """Call once per independent, executed observation. Missing evidence cannot support a match."""
        if self.finished:
            raise ValueError('review already finished')
        self.attempts+=1
        cfg=self.thresholds
        if score is not None and math.isfinite(score):
            self.scores.append(float(score))
            # Insist on usable evidence from the current view, which is also the view handed downstream.
            if score>=cfg.low:
                value=aggregate(cfg.method,self.scores)
                if value>=cfg.confirm:
                    self.finished=True
                    return 'confirmed',value
        if self.attempts>=cfg.max_reviews:
            self.finished=True
            return 'exhausted',None
        return 'continue',None
