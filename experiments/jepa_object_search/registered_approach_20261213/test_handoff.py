import unittest
import numpy as np
from types import SimpleNamespace as Box
from test_instance_priority import Fake
from test_oblique import bearing
from edge_handoff import can_enter_local_range

def make(yaw=0,horizontal=4.15):
    a=Fake()
    view=bearing(yaw,horizontal,0.,0.)
    a._foot=lambda k:'clear'
    a._local_view=lambda obs,iid:(False,3,'x',view,'outside_review_range')
    a._metric_instance_anchors={'x':Box(component=2,point=np.array([0,0,horizontal]),source_step=3)}
    b=Box(step=4,hfov=120,metric_depth=lambda:np.full((518,518),horizontal))
    a._metric_instance_camera=Box(frames={4:Box(bundle=b,component=2,pose=np.eye(4))})
    return a

class Entry(unittest.TestCase):
    def test_enters_by_one_forward_step(self):
        a=make()
        self.assertEqual(a.tick(),1)
        self.assertEqual(a._approach['used'],1)
        self.assertEqual(a.target_instance_id,7)
        a._review_observed_instance.assert_not_called()

    def test_preserve_local_priority(self):
        a=make()
        v=a._local_view(None,7)
        a._inbox[9]=dict(wait=-1,at=6,attempts=0,fresh=True)
        a._local_view=lambda obs,iid:v if iid==7 else (False,3,'y',bearing(0,3.6),'outside_review_range')
        a.tick()
        self.assertEqual(a.target_instance_id,9)

    def test_insufficient_or_conflicting_depth(self):
        for case in ('occluded','old','map','blocked','low','previous','congested','budget'):
            a=make()
            if case=='occluded':a._metric_instance_camera.frames[4].bundle.metric_depth=lambda:np.ones((518,518))
            if case=='old':a._metric_instance_camera.frames[4].bundle.step=2
            if case=='map':a._metric_instance_anchors['x'].component=1
            if case=='blocked':a._clearance=lambda obs,k:'blocked'
            if case=='low':a._foot=lambda k:'unknown'
            if case=='previous':a._last_motion_failed=True
            if case=='congested':a._leg_ready=lambda:True
            if case=='budget':a.obs.max_steps=8
            a.tick()
            self.assertIsNone(a._approach,case)

    def test_no_inflation_of_local_radius(self):
        for yaw,flat in ((16,4.25),(0,4.26),(30,4.05)):
            a=make(yaw,flat)
            a.tick()
            self.assertIsNone(a._approach)
if __name__=='__main__':
    unittest.main()
