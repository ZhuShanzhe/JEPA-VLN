"""Exercise the installed Habitat-side adapter, its CPU worker, and measured source geometry."""
import json
from types import SimpleNamespace as S
from unittest.mock import patch

import cv2
import numpy as np
import native_route_agent as policy
from layout_memory import OccupancyPatch


def main():
    a=policy.NativeRouteAgent.__new__(policy.NativeRouteAgent)
    a.align_R=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    a.target_instance_id=None
    a.instance_store=S(_candidate_to_observation={})
    a._last_motion_failed=False
    a._proposal_queue={'native':dict(candidate_id='native',bbox=[180,200,280,325],status='pending',frame_id=11,step=4)}
    obs=S(step_count=4,previous_action=2,episode_id='test-room',max_steps=300)
    rev=dict(num_loop_closures=0,num_submaps=3)
    pose=np.eye(4);pose[:3,3]=[2,3,4]
    a.client=S(resolve_candidates=lambda ids:{'candidates':{'native':dict(found=True,point=[2.1,3.2,5.])}},
        get_frame_pose=lambda f:pose.copy(),get_state=lambda:rev,
        get_frame_image=lambda f:({'found':True},cv2.imencode('.png',np.full((518,518,3),100,np.uint8))[1].tobytes()))
    v=dict(source_frame_id=13,frame_id=13,scale=2,map_pose=(4,-2,0.),map_revision=rev,
        rgb=np.zeros((192,192,3),np.uint8),depth=np.full((192,192),4.,np.float32))
    cells=np.ones_like(OccupancyPatch(0.,0.,'check',0,0).cells)
    def native(agent,o,node):
        assert tuple(node.observation_ids)==()
        return v,'ok'
    out=[]
    a._route_log=lambda o,event,**kw:out.append((event,kw))
    with patch.object(policy.sensor_bridge,'project_native',side_effect=native),patch.object(policy,'camera_patch',return_value=cells):
        p,why=a._route_inputs(obs,dict(cid='native',fid=11,bbox=[180,200,280,325]))
        assert why=='mapped_source' and np.isclose(p[1]['boxes'][0][-1],2)
        assert np.isclose(p[1]['anchors'][0][1],-.21)
        action=a._route_action(obs,'explore')
        assert action in (1,2,3) and out[-1][0]=='route_chosen'
        a._route_channel.close()
    print(json.dumps(dict(source_depth_m=2.,anchor_height_relative_m=-.21,first_action=action,
                          safe_candidates=out[-1][1]['candidate_count'],loaded_frozen_worker=True)))


if __name__=='__main__':main()
