import json
import numpy as np
from route_worker import ROOT,query,frozen,OccupancyPatch,route_features
from view_worker import describe_candidate


def main():
    worker=frozen.Worker()
    means=np.asarray(worker.ranker.mu).reshape(-1)[-32:]
    patch=OccupancyPatch(0.,0.,'check',0,0)
    patch.cells.fill(1)
    source=np.array([.3,.4,2.])
    box=np.array([.55,.45,.15,.28,2.])
    hidden=[2,3,7]
    kept=[i for i in range(32) if i not in hidden]
    for p in ((2,),(3,),(1,1),(2,1,1,3),(3,3,1)):
        old=describe_candidate(p,patch,np.zeros(2),0.,source,box)
        new=route_features(p,patch,source,means)
        np.testing.assert_allclose(new[kept],old[kept],atol=1.e-6)
        np.testing.assert_allclose(new[hidden],means[hidden],atol=1.e-6)
    rgb=np.full((192,192,3),128,np.uint8)
    packet=dict(rgb=rgb,depth=np.full((192,192),4.,np.float32),cells=patch.cells,
                anchors=np.asarray([source]),boxes=np.asarray([box]),crop_0=rgb[35:68,40:92])
    good=query(worker,packet,dict(step=3,remaining=5,resume=None))
    assert 1<=len(good['actions'])<=5 and good['reason']=='frozen_route_utility'
    patch.cells.fill(2)
    stopped=query(worker,packet,dict(step=4,remaining=3,resume=[1]))
    assert not stopped['actions'] and stopped['reason']=='clearance_changed'
    print(json.dumps(dict(real_checkpoint=True,comparable_route_features=29,neutral_inputs=hidden,
          pose_menu_examples=5,real_route=good,blocked_resume_veto=True)))


if __name__=='__main__':main()
