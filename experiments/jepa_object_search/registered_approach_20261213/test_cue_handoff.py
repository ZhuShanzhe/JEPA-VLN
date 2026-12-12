"""Source checks, admission, route safety and ownership without a model call."""
import unittest
from types import SimpleNamespace as State
from unittest.mock import Mock, patch
from hashlib import sha256

import numpy as np
import cv2

from cue_handoff import bind, fresh_selection, useful_route, try_redirect, install


class Selection(unittest.TestCase):
    def setUp(self):
        self.cam = State(step=7, rgb=np.ones((518,518,3),np.uint8)*100,
                         measured_pose=np.eye(4),hfov=90.,
                         metric_depth=lambda:np.full((518,518),3.))
        self.obs = State(step_count=7,max_steps=300)
        self.ray = dict(stamp=4,quality=.9,point=np.array([0.,-3.]),
                        altitude=0.,origin=np.array([0.,1.]))
        self.other = dict(self.ray,point=np.array([1.5,-3.]))
        self.rect = [.44,.44,.56,.56]
        self.key=(37,6)
        source=cv2.imencode('.jpg',self.cam.rgb)[1].tobytes()
        item=dict(fid=37, mid=6, step=7, source=source, digest=sha256(source).hexdigest(),
                  box=self.rect,status='waiting')
        frame=dict(step=7,rgb=source,selected_overlay_hash='test',groups=[(0,[6])])
        self.job=dict(point=self.other['point'],kind='visual_bearing',hint=self.other,
                      path=[1]*10, deadline=30, born=4, stand=1.2, used=3)
        self.agent=State(_va_job=self.job,_va_at=6,_door_track=None,_last_motion_failed=False,
             _registered_leg=lambda:False,_door_idle=lambda:True,_motion_protected=lambda obs:False,
             _low_map=State(last_step=7,cells={}),_area_cut=2,_va_rays=[self.ray,self.other],
             _capture_geometry={7:self.cam},_early_views={self.key:item},
             _cue_frames={37:frame},_route_log=Mock(),_er_edges=[],
             _obstacle_body_radius=.16,_low_pose=np.array([0.,0.,np.pi]))
        self.item=item
        self.frame=frame

    def test_two_views(self):
        v=bind([self.ray,self.other],self.cam,self.rect,4)
        self.assertIsNotNone(v)
        self.assertLess(v['fit'],.02)
        self.assertEqual(v['stamp'],7)

    def test_disagreement(self):
        for other in (dict(self.ray,quality=.1),dict(self.ray,origin=np.zeros(2)),
                      dict(self.ray,stamp=3),dict(self.ray,altitude=2.)):
            self.assertIsNone(bind([other],self.cam,self.rect,4))
        self.assertIsNone(bind([self.ray,self.ray],self.cam,self.rect,4))
        for d in (.7,np.nan,4.):
            self.cam.metric_depth=lambda:np.full((518,518),d)
            self.assertIsNone(bind([self.ray],self.cam,self.rect,4))
        self.cam.measured_pose=None
        self.assertIsNone(bind([self.ray],self.cam,self.rect,4))

    def test_original(self):
        def current():
            return fresh_selection(self.agent,self.obs,self.cam,self.key,self.item)
        self.assertTrue(current())
        for data,name,bad in [(self.item,'step',6),(self.item,'digest','invalid'),
                              (self.item,'mid',3),(self.item,'status','registered'),
                              (self.frame,'groups',[]),(self.frame,'rgb',b'x')]:
            old=data[name]
            data[name]=bad
            self.assertFalse(current())
            data[name]=old
        self.cam.rgb[:]=225
        self.assertFalse(current())

    def test_control(self):
        for field,bad in [('_door_track',True),('_door_idle',lambda:False),
                          ('_registered_leg',lambda:True),('_motion_protected',lambda obs:True),
                          ('_last_motion_failed',True),('_area_cut',5),('_va_at',7)]:
            a=State(**vars(self.agent))
            setattr(a,field,bad)
            try_redirect(a,self.obs)
            self.assertFalse(a._route_log.called)
        for name,bad in [('path',[]),('kind','unvisited_floor'),('used',0),
                         ('deadline',7),('redirected',True)]:
            a=State(**vars(self.agent))
            a._va_job=dict(self.job,**{name:bad})
            try_redirect(a,self.obs)
            self.assertFalse(a._route_log.called)
        self.agent._low_map.last_step=6
        try_redirect(self.agent,self.obs)
        self.assertFalse(self.agent._route_log.called)

    def test_route(self):
        v=bind(self.agent._va_rays,self.cam,self.rect,4)
        good=([1]*7,np.array([0.,-1.75]),1.75)
        old=[2]*3+[1]*7
        self.job['path']=old
        def check(plan):
            with patch('visual_approach.connected_route',return_value=plan):
                return useful_route(self.agent,self.obs,self.job,v)
        self.assertIs(check(good),good)
        self.assertIsNone(check(None))
        self.assertIsNone(check(([1]*11,*good[1:])))
        self.assertIsNone(check(([2]*7,*good[1:])))
        self.job['path']=[1]*8
        self.assertIsNone(check(good))
        self.job['path']=old
        self.obs.max_steps=17
        self.assertIsNone(check(good))

    def test_cost_and_identity(self):
        self.job['path']=[2]*3+[1]*7
        with patch('visual_approach.connected_route',return_value=([1]*7,np.array([0.,-1.75]),1.75)):
            try_redirect(self.agent,self.obs)
            try_redirect(self.agent,self.obs)
        self.assertTrue(self.job['redirected'])
        self.assertEqual((self.job['born'],self.job['deadline'],self.job['used']),(4,30,3))
        self.assertEqual(sum(c.args[1]=='visual_selection_redirect'
                             for c in self.agent._route_log.call_args_list),1)
        self.assertEqual(self.item['status'],'waiting')
        self.assertIsNone(self.job['expected'])
        self.assertIs(self.agent._early_views[self.key],self.item)

    def test_delegate(self):
        class Base:
            def _va_step(self,obs):
                return 42
        a=install(Base())
        install(a)
        self.assertEqual(a._va_step(self.obs),42)


if __name__=='__main__':
    unittest.main()
