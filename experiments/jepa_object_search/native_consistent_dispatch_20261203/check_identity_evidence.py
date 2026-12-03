"""Exercise calibrated cross-view transport using two known cameras, depth and actual RGB/JPEG bytes."""
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace as S
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'most_live_revisit'))
from identity_evidence import STRIDE, identity_evidence


def camera(fid, cx):
    h = 518
    y, x = np.mgrid[:h,:h]
    world = np.stack(((x+.5-259)*3/300+cx, (y+.5-259)*3/300, np.full(x.shape,3)),axis=-1)
    px, py = world[:,:,0], world[:,:,1]
    # Stable smooth RGB texture sampled in world space.
    rgb = np.stack([np.rint(125+82*np.sin(px+py)),np.rint(120+66*np.cos(2*px-py)),
                    np.rint(115+71*np.sin(px-2*py))],axis=-1).astype(np.uint8)
    raw = cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))[1].tobytes()
    grid = world[::STRIDE,::STRIDE]; colors=rgb[::STRIDE,::STRIDE]
    pose=np.eye(4);pose[0,3]=cx
    frame=dict(frame_id=fid,pose=pose,points=grid.reshape(-1,3),rows=np.repeat(np.arange(0,h,STRIDE),
               grid.shape[1]),colors=colors.reshape(-1,3))
    targets=[((np.abs(px-center)<.27)&(np.abs(py)<.62)) for center in (-.65,.65)]
    return frame,raw,targets


def main():
    frames={i:camera(i,offset) for i,offset in [(1,0),(2,.23),(3,.51)]}
    class Client:
        last_frame_snapshot_revision={'num_submaps':1, 'num_loop_closures':0}
        def get_frame_points(self,stride):
            assert stride==STRIDE
            return [v[0] for v in frames.values()]
        def get_frame_image(self,f):
            return dict(found=True,frame_id=f),frames[f][1]
    observations={}; surfaces={}
    for frame,(_,raw,masks) in frames.items():
        for n,m in enumerate(masks):
            k=2*frame+n
            observations[k]=S(candidate_id=str(k),frame_id=frame)
            surfaces[str(k)]=dict(fid=frame,mask=m.copy(),raw_hash=sha256(raw).hexdigest())
    node=S(observation_ids=[2])
    store=S(get=lambda i:node,get_observation=observations.get)
    agent=S(client=Client(),_last_observation=S(episode_id='synthetic',step_count=1),
            _surface=surfaces,instance_store=store)
    ev=lambda k:identity_evidence(agent,k,1)
    assert ev(2)['relation']=='same' and ev(3)['relation']=='distinct'
    assert ev(4)['relation']=='same' and ev(5)['relation']=='distinct'
    node.observation_ids=[2,5]
    assert ev(6)['reason']=='conflicting_instance_observations'
    node.observation_ids=[2]
    surfaces['4']['raw_hash']='different'
    assert ev(4)['relation']=='unknown'
    del surfaces['4']
    assert ev(4)['relation']=='unknown'
    del surfaces['3']
    # Other visible region required for cross-view exclusion.
    assert ev(5)['relation']=='unknown'
    frames[2][0]['points'][:]=np.nan
    agent._last_observation.step_count+=1
    assert ev(5)['relation']=='unknown'
    print('Same-frame, translated cameras, conflicting identity, source binding, missing region and missing depth checks passed.')


if __name__=='__main__': main()
