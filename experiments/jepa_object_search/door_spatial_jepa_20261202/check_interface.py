"""Exercise refresh, worker inference, native nomination, and stale-map rejection."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from spatial_agent import SpatialDoorAgent, refresh_views
from spatial_worker import SpatialProcess

HERE=Path(__file__).resolve().parent


class Mapper:
    def __init__(self, meta, geometry, scale):
        self.meta=meta
        self.geometry=geometry
        self.scale=scale
        self.revisions=iter([2]*40)

    def get_state(self):
        return dict(num_submaps=1,num_loop_closures=next(self.revisions))

    def get_frame_pose(self, frame):
        row=self.geometry[frame]
        yaw=row[3]
        result=np.eye(4)
        result[:3,:3]=[[math.sin(yaw),0,math.cos(yaw)],[-math.cos(yaw),0,math.sin(yaw)],[0,-1,0]]
        result[:3,3]=row[:3]/self.scale
        return result

    def resolve_candidates(self, ids):
        return {i:dict(found=True,point=(self.geometry[i,4:7]/self.scale).tolist(),
                       depth_std=float(self.geometry[i,7]/self.scale),num_points=100)
                for i in ids}

    def candidate(self,index):
        return dict(white='yes',native=dict(candidate_id=index,bbox=self.meta[index]['box']),
                    point=self.geometry[index,4:7]/self.scale)


def main():
    p=np.load(HERE/'private_rgbd_panel.npz')
    meta=json.loads(str(p['meta']))
    geometry=p['geometry']
    keys={r['tag']:i for i,r in enumerate(meta)}
    first,small,complete=(keys[k] for k in ('first_native','second_native','second_full'))
    mapper=Mapper(meta,geometry,.37)
    agent=SpatialDoorAgent.__new__(SpatialDoorAgent)
    agent.align_R=np.eye(3)
    agent.client=mapper
    notes=[]
    agent._door_event=lambda obs,name,**kw: notes.append((name,kw))
    agent._spatial_worker=SpatialProcess(HERE/'bounded_shared.pt')

    def source(index):
        payload=p[f'rgb_{index}'].tobytes()
        return SimpleNamespace(frame=index,step=meta[index]['step'],jepa_jpeg=payload)

    def compare(i,j):
        return agent._match_frame(SimpleNamespace(),source(i),[mapper.candidate(i)],None,
                    source(j),[mapper.candidate(j)],None,mapper.scale)

    try:
        restored=refresh_views(mapper,agent.align_R,mapper.scale,first,[mapper.candidate(first)])
        assert np.allclose(restored[2][0],geometry[first],atol=1e-6)
        hits=compare(first,complete)
        assert len(hits)==1 and hits[0][0]==0
        assert not compare(first,small)
        # Select a different physical door with valid depth and in-range map position.
        contenders=[j for j,r in enumerate(meta) if r['tag']=='complete' and r['identity']!=meta[first]['identity']
                    and np.isfinite(geometry[j,4:8]).all() and geometry[j,7]<.26]
        assert contenders
        for contender in contenders:
            assert not compare(first,contender)
        mapper.revisions=iter((2,3))
        assert not compare(first,complete)
        assert notes[-1]==('door_spatial_skipped',{'reason':'map_revision_changed'})
        summary=dict(complete_nominated=True,small_patch_nominated=False,
                     different_door_crops_checked=len(contenders),different_door_nominations=0,
                     stale_map_rejected=True,complete_score=hits[0][1])
        (HERE/'interface_results.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary))
    finally:
        agent._spatial_worker.close()


if __name__=='__main__':
    main()
