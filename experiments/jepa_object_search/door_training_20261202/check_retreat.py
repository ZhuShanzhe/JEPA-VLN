"""Validate the native action menu and map-coverage veto."""
from types import SimpleNamespace
import numpy as np

from retreat_worker import choose_retreat
from retreat_menu import terminal
from layout_memory import DX, DZ


if __name__=="__main__":
    rng=np.random.default_rng(44)
    encoder=SimpleNamespace(encode=lambda _:rng.normal(size=(2,1024)).astype(np.float32))
    ranker=SimpleNamespace(score=lambda c,f:{k:np.ones(len(f))*.8 for k in ("reach","clear","near","joint")})
    packet=dict(anchors=np.array([[.2,0.,.7]]),boxes=np.array([[.6,.5,.5,.95,.7]]),
                crop_0=np.zeros((128,128,3),np.uint8),rgb=np.zeros((192,192,3),np.uint8),
                depth=np.ones((192,192),float)*2.5,cells=np.ones(DX.shape,np.uint8))
    meta=dict(step=0,remaining=17,resume=None)
    plan=choose_retreat(encoder,ranker,packet,meta)
    assert plan["reason"]=="learned_retreat"
    assert set(plan["actions"])<={1,2,3}
    assert terminal(tuple(plan["actions"]))[0][1]<-.08
    packet["cells"][DZ<0]=0
    blocked=choose_retreat(encoder,ranker,packet,meta)
    assert blocked["reason"]=="retreat_unobserved_or_blocked" and not blocked["actions"]
    print("passed: native retreat actions and the original map-coverage veto")
