"""Regression cases for sparse metric evidence and asynchronous mask retrieval."""
from types import SimpleNamespace

import numpy as np

from anchored_depth import box_center_support,raw_instance_surface,reference_support
from pending_picks import PendingPicks,equivalent_ids,mask_signature
from source_evidence import refresh_masked_point,registered_mask_match


def measured_neighborhood():
    view={"c2w":np.eye(4),"K":np.array([[96,0,96],[0,96,96],[0,0,1]])}
    origin=np.zeros(3)
    r=np.eye(3)
    point=(0.,0.,2.)
    depth=np.zeros((192,192))
    source=np.full((192,192,2),-1)
    yy,xx=np.mgrid[95:98,100:103]
    depth[yy,xx]=2
    source[yy,xx]=np.stack((xx,yy),axis=-1)
    assert box_center_support(depth,(76,76,116,116))==0
    point_found,reason=reference_support(point,(76,76,116,116),view,origin,r,depth,source)
    assert point_found is not None and point_found[2]==2 and reason=="measured_instance_neighborhood"
    assert reference_support((0.,0.,1.),(76,76,116,116),view,origin,r,depth,source)[0] is None
    source[yy,xx]=160
    assert reference_support(point,(76,76,116,116),view,origin,r,depth,source)[0] is None


def geometric_recovery():
    yy,xx=np.mgrid[:33,:33]*6
    grid=np.stack(((xx-96)/48,(yy-96)/48,np.full_like(xx,2)),axis=-1)
    view={"c2w":np.eye(4),"K":np.array([[96,0,96],[0,96,96],[0,0,1]]),"grid":grid,"stride":6}
    source=np.full((192,192,2),-1)
    args=((0.,0.,2.),(70,70,125,125),view,np.zeros(3),np.eye(3))
    supported,_=raw_instance_surface(*args,np.zeros((192,192)),source)
    assert supported is not None and supported[0][2]==2
    assert raw_instance_surface(*args,np.ones((192,192)),source)[0] is None
    assert raw_instance_surface(*args,np.full((192,192),2.),source)[0] is None


def pick_queue():
    work=PendingPicks()
    a=dict(mask_ids=[2],query="first",goal_index=None,step=5)
    b=dict(mask_ids=[3],query="second",goal_index=None,step=5)
    work.add(17,a)
    work.add(17,b)
    work.add(17,a)
    assert len(work.items)==2
    assert not list(work.drain(6,lambda _:False,lambda *_:None))
    assert not list(work.drain(7,lambda _:True,lambda *_:{"error_code":"FRAME_NOT_READY"}))
    successes=list(work.drain(8,lambda _:True,lambda _,entry:{"candidates":entry["mask_ids"]}))
    assert [(m[1]["query"],m[2]["candidates"]) for m in successes]==[("first",[2]),("second",[3])]
    assert not work.items
    work.add(17,a)
    assert list(work.drain(30,lambda _:False,lambda *_:None))[0][2]["error_code"]=="PICK_EVIDENCE_TIMEOUT"


def segmentation_refresh():
    source=dict(mask_id=2,bbox=[100,100,200,220],centroid=[150,160],area_frac=.01)
    sig=mask_signature(source)
    same=dict(source,mask_id=11)
    shifted=dict(source,mask_id=2,bbox=[400,100,500,220],centroid=[450,160])
    assert equivalent_ids([sig],[shifted,same])==[11]
    assert equivalent_ids([sig],[shifted]) is None
    assert equivalent_ids([sig],[same,dict(same,mask_id=12)]) is None
    record=SimpleNamespace(frame_id=8,pixel=source["centroid"],bbox=np.asarray(source["bbox"])*.518)
    assert registered_mask_match(record,[shifted,same])==11
    assert registered_mask_match(record,[same,dict(same,mask_id=12)]) is None
    client=SimpleNamespace(som_segment=lambda _:({"masks":[same]},b""),
                           pick_segment=lambda f,m:{"candidates":[dict(frame_id=f,mask_id=m[0],candidate_id="test")]},
                           resolve_candidate=lambda _:{"found":True,"num_points":23,"depth_std":.015,"point":[1.,0.,1.]})
    p,why=refresh_masked_point(client,record,2.)
    assert why=="ok" and np.allclose(p,[2.,0.,2.])


if __name__=="__main__":
    measured_neighborhood()
    geometric_recovery()
    pick_queue()
    segmentation_refresh()
    print("passed: centre hole, correct source, background/occlusion rejection, distinct requests, retry, timeout, mask refresh")
