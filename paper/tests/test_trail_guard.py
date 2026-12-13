import math
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np
import trail_guard as guard


class RouteHistory(TestCase):
    def setUp(self):
        self.old = np.array([[i/4., 0.] for i in range(16)])
        self.reverse = self.old[::-1].copy()

    def test_same_direction(self):
        self.assertIsNone(guard.retrace(self.old, self.old))

    def test_crossing(self):
        across = [[1., j/4.] for j in range(-8,9)]
        self.assertIsNone(guard.retrace(self.old, across))

    def test_reverse_then_leave(self):
        path = list(self.reverse[:10]) + [[1.5,i/4] for i in range(1,12)]
        self.assertTrue(guard.retrace(self.old,path))

    def test_return_not_measured_from_first_pose(self):
        self.assertIsNone(guard.retrace(self.old, self.reverse[:4]))
        self.assertIsNone(guard.retrace(self.old, np.repeat(self.old[:1],18,axis=0)))

    def test_rigid_transform(self):
        r = np.array([[math.cos(1.), -math.sin(1.)],[math.sin(1.), math.cos(1.)]])
        self.assertTrue(guard.retrace(self.old @ r + 50., self.reverse @ r + 50.))

    def test_floor_and_gaps(self):
        older = np.c_[self.old, np.zeros(len(self.old))]
        upstairs = np.c_[self.reverse, np.full(len(self.reverse),3.)]
        self.assertIsNone(guard.retrace(older, upstairs))
        separated = [*self.reverse[:3],[2.,2.],*self.reverse[8:11]]
        self.assertIsNone(guard.retrace(self.old, separated))

    def test_missing_data(self):
        self.assertIsNone(guard.retrace([], self.old))
        self.assertIsNone(guard.retrace(self.old, []))
        unknown = self.old.copy()
        unknown[0,0] = float("nan")
        self.assertIsNone(guard.retrace(unknown,self.old))

    def test_only_weak_cue_replacing_unfinished_local_exploration(self):
        frames = {}
        for n,pos in enumerate(self.old):
            frames[n] = np.eye(4)
            frames[n][:3,3] = [pos[0],1.5,pos[1]]
        messages = []
        leg = dict(path=[1,1],local_extension=True)
        a = NS(_xm=NS(leg=leg),_area_cut=14,_er_poses=frames,
               _low_pose=np.array([3.75,0.,math.pi/2.]),
               _route_log=lambda obs,what,**kw: messages.append(what))
        obs = NS(step_count=15)
        def should_wait():
            return guard.preserve(a,obs,dict(stamp=15),((1,)*10,None,None))
        def simulate(pose,path):
            for j in range(1,len(path)+1):
                yield (pose[0]-.25*j,pose[1],pose[2])
        with patch.dict('sys.modules',visual_approach=NS(simulate=simulate)):
            self.assertTrue(should_wait())
            self.assertEqual(leg,dict(path=[1,1],local_extension=True))
            self.assertIs(a._xm.leg,leg)
            leg['local_extension']=False
            self.assertFalse(should_wait())
            leg.update(local_extension=True,path=[])
            self.assertFalse(should_wait())
            a._xm.leg=None
            self.assertFalse(should_wait())
        self.assertEqual(messages,['old_route_deferred'])

    def test_hook_rejects_duplicate_or_unknown_contracts(self):
        base = "            if data and np.linalg.norm(data[1]-v['point'])>1.95:data=None"
        with self.assertRaises(ValueError):guard.patch(guard.patch(base))
        with self.assertRaises(ValueError):guard.patch("")

if __name__=='__main__':
    main()
