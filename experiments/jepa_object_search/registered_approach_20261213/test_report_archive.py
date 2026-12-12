from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock
import numpy as np
import report_archive as ra
import sight_guard as sg


def patch(n,dx=0,dy=0,z=2.,colour=157):
    image=np.full((518,518,3),colour,dtype=np.uint8)
    mask=np.zeros(image.shape[:2],bool)
    mask[247+dy:271+dy,247+dx:271+dx]=True
    camera=S(step=n,rgb=image,hfov=90.,measured_pose=np.eye(4),
             metric_depth=lambda:np.full(mask.shape,z))
    return ra.view(camera,mask,[(259+dx)*1000/518,(259+dy)*1000/518])


class Identity(unittest.TestCase):
    def test_same(self):
        self.assertTrue(ra.overlaps(patch(3),patch(12)))
        self.assertFalse(ra.overlaps(patch(3),patch(3)))

    def test_neighbors(self):
        a=patch(1)
        for b in [patch(2,dx=27),patch(2,dy=27),patch(2,dx=19),patch(2,dy=16)]:
            self.assertLess(np.linalg.norm(a.point-b.point),.32)
            self.assertFalse(ra.overlaps(a,b))

    def test_range_and_colour(self):
        a=patch(3)
        self.assertFalse(ra.overlaps(a,patch(4,z=2.12)))
        self.assertFalse(ra.overlaps(a,patch(4,colour=10)))
        self.assertFalse(ra.overlaps(a,patch(4,z=2.7)))

    def test_ambiguous(self):
        obs=S(episode_id='a',goal_text='item')
        a=S(instance_store=S(get=lambda k:S(reported=True,report_claim_id=k)))
        bank=ra.current(a,obs)
        for k in (3,8):
            bank[k,k]=(patch(k),1,obs.goal_text,'c')
        camera=S(step=9,rgb=np.full((518,518,3),157,dtype=np.uint8),hfov=90.,
                 measured_pose=np.eye(4),metric_depth=lambda:np.full((518,518),2.))
        def identify(index):
            return ra.match(a,obs,camera,patch(9).mask,[500.,500.],index)
        self.assertIsNone(identify(1))
        bank.pop((3,3))
        self.assertIsNone(identify(2))
        self.assertEqual(identify(1)[0],(8,8))
        a._area_cut=6
        self.assertEqual(identify(1)[0],(8,8))
        obs.episode_id='b'
        self.assertIsNone(identify(1))

    def test_bad_origin(self):
        m=patch(1).mask
        self.assertIsNone(ra.view(None,m,[500.,500.]))
        self.assertIsNone(ra.view(S(measured_pose=None),m,[500.,500.]))
        self.assertIsNone(ra.view(S(measured_pose=np.eye(4),rgb=m),np.zeros_like(m),[500.,500.]))


class Sight(unittest.TestCase):
    def test_traces(self):
        ray=np.array([0.,0.,.25])
        target=np.array([0.,0.,3.])
        def check(depth):
            v=S(measured_pose=np.eye(4),hfov=90.,metric_depth=lambda:np.full((128,128),depth))
            return sg.support(ray,target,[v,v])
        self.assertEqual(check(3.),1.)
        self.assertLess(check(1.),.4)
        self.assertIsNone(check(float('nan')))

    def test_no_takeover(self):
        obs=S(step_count=17,max_steps=300)
        frame=S(step=17,measured_pose=np.diag([1.,-1.,-1.,1.]),hfov=90.,
                metric_depth=lambda:np.full((518,518),.7))
        leg=dict(path=(1,1),used=4,local_extension=True)
        a=S(_xm=S(leg=leg),_site=(np.zeros(2),np.array([0.,-1.])),_low_pose=np.zeros(3),
            _low_map=S(last_step=17),_capture_geometry={16:frame,17:frame},_route_log=Mock())
        v=dict(stamp=17,point=np.array([0.,1.]),distance=1.,origin=np.zeros(2),altitude=0.)
        path=((1,)*10,None,3.)
        self.assertTrue(sg.preserve(a,obs,v,path))
        old=S(step=9,measured_pose=frame.measured_pose.copy(),hfov=90.,
              metric_depth=lambda:np.full((518,518),6.))
        a._capture_geometry[9]=old
        self.assertFalse(sg.preserve(a,obs,v,path))
        a._area_cut=16
        self.assertTrue(sg.preserve(a,obs,v,path))
        self.assertIs(a._capture_geometry[9],old)
        self.assertEqual(a._route_log.call_args.kwargs['area_start'],16)
        a._area_cut=9
        self.assertFalse(sg.preserve(a,obs,v,path))
        self.assertEqual(leg,dict(path=(1,1),used=4,local_extension=True))
        self.assertFalse(sg.preserve(a,obs,v,((1,)*10,None,1.)))
        self.assertFalse(sg.preserve(a,obs,v,((1,1,1),None,3.)))
        a._site=None
        self.assertFalse(sg.preserve(a,obs,v,path))
        a._xm.leg=None
        self.assertFalse(sg.preserve(a,obs,v,path))


if __name__=='__main__':
    unittest.main()
