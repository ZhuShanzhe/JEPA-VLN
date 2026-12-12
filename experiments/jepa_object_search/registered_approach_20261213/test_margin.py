import unittest
import numpy as np
from types import SimpleNamespace as Box
from unittest.mock import Mock
from view_margin import proposal,choose

class Geometry(unittest.TestCase):
    def test_visible_clear(self):
        d=np.ones((518,518))*2.08
        self.assertIsNotNone(proposal(d,[0.,0.,2.08],0,120,.25,2.15))
        self.assertIsNone(proposal(d,[0.,0.,1.99],0,120,.25,2.15))
        self.assertIsNone(proposal(d,[1.85,0.,1.35],0,90,.25,2.15))
        self.assertIsNone(proposal(d,[0.,0.,float('nan')],0,90,.25,2.15))
    def test_depth_gap(self):
        for fill in (.8,np.inf,0.,np.nan):
            d=np.full((518,518),fill)
            self.assertIsNone(proposal(d,[0.,0.,2.10],0,120,.25,2.15))
    def test_projected_occlusion(self):
        d=np.full((518,518),2.1)
        d[:,258:268]=.9
        self.assertIsNone(proposal(d,[0.,0.,2.1],0,120,.25,2.15))
    def test_controller(self):
        anchor=Box(point=[0.,0.,2.1],component=1)
        frame=Box(component=1,pitch_deg=0,pose=np.eye(4),bundle=Box(step=8,hfov=120,metric_depth=lambda:np.full((518,518),2.1)))
        obs=Box(step_count=8,max_steps=300,episode_id='test')
        a=Box(_metric_instance_camera=Box(frames={8:frame}),_metric_instance_anchors={'a':anchor},
              _leg_ready=lambda:False,_probe_ready=lambda:False,_last_motion_failed=False,
              _foot=lambda i:'clear',_clearance=lambda o,i:'clear',_route_log=Mock(),_obstacle_heading=0)
        t=dict(used=5,stale=0,iid=1)
        self.assertFalse(choose(a,obs,t,'a',(0,0,2.1,2.1,2.1)))
        self.assertEqual(t['used'],5)
        anchor.point=[-.75,0.,1.97]
        frame.bundle.metric_depth=lambda:np.full((518,518),1.97)
        def select():return choose(a,obs,t,'a',(20.84,0,2.108,1.97,2.108))
        for prop,value in [('_last_motion_failed',True),('_leg_ready',lambda:True),('_probe_ready',lambda:True),
                ('_foot',lambda k:'unknown'),('_clearance',lambda o,i:'blocked')]:
            was=getattr(a,prop)
            setattr(a,prop,value)
            self.assertFalse(select())
            setattr(a,prop,was)
        frame.component=0
        self.assertFalse(select())
        frame.component=1
        self.assertTrue(select())
        self.assertFalse(select())
        self.assertEqual(t['used'],6)
        self.assertEqual(a._route_log.call_count,1)

if __name__=='__main__':unittest.main()
