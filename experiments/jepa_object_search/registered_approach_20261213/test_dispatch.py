"""Exercise the dispatcher with real delayed/paused flags and fake sensor inputs."""
import unittest
from types import SimpleNamespace as Box
from test_handoff import make

def late():
    a=make()
    a._inbox[7].update(fresh=False,at=4,rev=(1,2))
    a._active_review=dict(group=4)
    a._acquire_lease=dict(saved=dict(target_instance_id=None))
    a._review_group_deferred={}
    a._motion_charge=4
    a._motion_next=4
    a._pending_resume=True
    a._metric_instance_anchors['old']=Box(**vars(a._metric_instance_anchors['x']))
    a._metric_instance_anchors['old'].source_step=2
    a._metric_node_observations=lambda node:[Box(candidate_id=k) for k in ('old','x')]
    a.instance_store.get=lambda i:a.n
    a._instance_plan_failures={7:1}
    return a

class Dispatch(unittest.TestCase):
    def test_boundary_with_confirmed_commit_parks_old_relook(self):
        a=late()
        self.assertEqual(a.tick(),1)
        self.assertEqual(a.target_instance_id,7)
        self.assertEqual(a._approach['used'],1)
        self.assertIsNone(a._acquire_lease)
        self.assertIsNone(a._motion_charge)
        self.assertIsNone(a._motion_next)
        self.assertIsNone(a._active_review)
        self.assertFalse(a._pending_resume)
        self.assertIsNone(a._priority_action(a.obs))
        self.assertEqual(a._approach['used'],1)
        a._review_observed_instance.assert_not_called()

    def test_do_not_interrupt_for_unreliable_or_stale_confirmation(self):
        for case in ('old','old2','weak','duplicate','conflict','other_owner','spent','blocked','active','other_map'):
            a=late()
            if case=='old':a._inbox[7]['at']-=1
            if case=='old2':a._inbox[7]['attempts']=1
            if case=='weak':a._metric_instance_anchors.pop('old')
            if case=='duplicate':a._metric_instance_anchors['old'].source_step=3
            if case=='conflict':a._metric_instance_anchors['old'].point=a._metric_instance_anchors['x'].point+.45
            if case=='other_owner':a._acquire_lease['saved']['target_instance_id']=5
            if case=='spent':a.obs.max_steps=6
            if case=='blocked':a._foot=lambda k:'unknown'
            if case=='active':a.target_instance_id=8
            if case=='other_map':a._metric_instance_anchors['old'].component=17
            self.assertEqual(a.tick(),3,case)
            self.assertIsNone(a._approach,case)
            self.assertIsNotNone(a._acquire_lease,case)
            self.assertEqual(a._motion_charge,4)
            a._review_observed_instance.assert_not_called()

if __name__=='__main__':unittest.main()
