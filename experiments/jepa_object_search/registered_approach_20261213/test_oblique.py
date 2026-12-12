import math
from types import SimpleNamespace as Box
import unittest
from unittest.mock import Mock

from oblique_approach import next_view
from test_instance_priority import Fake

def bearing(yaw,flat,up=-.18,pitch=-15):
    a,p=math.radians(yaw),math.radians(pitch)
    depth=flat*math.cos(a)*math.cos(p)+up*math.sin(p)
    return yaw, math.degrees(math.atan2(up,flat))-pitch, flat, depth, math.hypot(flat,up)

def make(view):
    a=Fake()
    frame=Box(pitch_deg=-15, bundle=Box(step=4,hfov=120,rgb=Box(shape=(518,518,3))))
    a._metric_instance_camera=Box(frames={4:frame})
    a._foot=lambda k:'clear'
    a._local_view=lambda obs,iid:(True,1,'x',view,'evidence_ready')
    a._review_observed_instance=Mock(return_value=6)
    return a

class Checks(unittest.TestCase):
    def test_advance_and_check_fresh_frame(self):
        for side in (-1,1):
            a=make(bearing(side*34,2.28))
            self.assertEqual(a.tick(),1)
            self.assertFalse(a._review_observed_instance.called)
            self.assertEqual(a._approach['used'],1)
            self.assertEqual(a.target_instance_id,7)
            a._local_view=lambda obs,iid:(True,1,'x',bearing(38,2.07),'evidence_ready')
            self.assertEqual(a.tick(),6)
            self.assertEqual(a._review_observed_instance.call_count,1)
            self.assertEqual(a._review_observed_instance.call_args.args[0].step_count,5)
            self.assertIsNone(a._approach)

    def test_old_handling_when_no_gain_or_no_room(self):
        for view in (bearing(10,2.22),bearing(47,1.55),bearing(54,2.28),bearing(5,1.1)):
            a=make(view)
            self.assertEqual(a.tick(),6)
        for state in ('unknown','blocked'):
            for key in ('_foot','_clearance'):
                a=make(bearing(33,2.27))
                setattr(a,key,lambda *args:state)
                self.assertEqual(a.tick(),6)
        a=make(bearing(33,2.27))
        a.obs.max_steps=5
        self.assertEqual(a.tick(),6)

    def test_protected_and_exhausted(self):
        for blocked in ('_probe_ready','_leg_ready','_last_motion_failed','used','stale','range_attempted'):
            a=make(bearing(30,2.28))
            a._choose_intent(a.obs)
            if blocked in ('used','stale','range_attempted'):
                a._approach[blocked]=20
            else:
                setattr(a,blocked,True if blocked=='_last_motion_failed' else lambda:True)
            self.assertEqual(a.tick(),6)
            a._review_observed_instance.assert_called_once()

    def test_no_second_translation_without_new_decision(self):
        a=make(bearing(31,2.26))
        self.assertEqual(a.tick(),1)
        a._metric_instance_camera.frames[5]=Box(pitch_deg=-15,bundle=Box(step=5,hfov=120,rgb=Box(shape=(518,518,3))))
        self.assertEqual(a.tick(),6)
        a._review_observed_instance.assert_called_once()

    def test_new_evidence_is_mandatory(self):
        a=make(bearing(30,2.26))
        self.assertEqual(a.tick(),1)
        a._local_view=lambda obs,iid:None
        self.assertNotEqual(a.tick(),6)
        a._review_observed_instance.assert_not_called()

    def test_projection_edges(self):
        for bad in (bearing(45,2.3),bearing(33,2.28,1.8),bearing(34,2.26,float('nan'))):
            self.assertIsNone(next_view(bad,-15,90,(518,518),.25,16,2.15))

if __name__=='__main__':
    unittest.main()
