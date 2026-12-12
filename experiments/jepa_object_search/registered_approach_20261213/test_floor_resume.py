"""Standard library only. Exercise the scheduling adapter without navigation."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import floor_resume as fr


class Native:
    def __init__(self):
        self.instance_store = NS(report_claims=[0], get=lambda i: None)
        self._low_map = NS(last_step=0, cells={})
        self._low_pose = (1., 1., 0.)
        self._area_tag, self._area_cut, self._area_entry = ('test',), 2, 3
        self._area_landed, self._er_room = True, 1
        self._va_job = dict(kind='unvisited_floor', born=5, used=2, deadline=14,
                            path=(3, 3), point=[4., 1.], stand=.15)
        self._inbox = {8: dict(at=8, wait=-1, attempts=0)}
        self._cue_ready_instances = {8}
        self._instance_plan_failures = {8: dict(last_step=9)}
        self._xm = NS(leg=None)
        self._last_motion_failed = self.blocked = self.protected = False
        self._door_track = self._active_review = None
        self._nav_recovery_queue = []
        self.freed = 0

    def _route_log(self, obs, event, **kw): pass
    def _motion_protected(self, obs): return self.protected
    def _registered_leg(self): return False
    def _room_state(self, obs): return self
    def _xm_free_leg(self): self.freed += 1
    def _va_close(self, obs, why): self._va_job = None
    def _door_idle(self): return not (self._inbox or self._cue_ready_instances)

    def _ae_drive(self, obs):
        if self._door_idle() and self._va_job:
            return self._va_step(obs)

    def _va_step(self, obs):
        j = self._va_job
        if obs.step_count >= j['deadline']:
            return self._va_close(obs, 'budget')
        if not self._door_idle():
            return
        if self.blocked:
            return self._va_close(obs, 'blocked_before_move')
        action, *j['path'] = j['path']
        j['used'] += 1
        return action


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.a = fr.install(Native())
        p = patch.object(fr, '_route', return_value=((1, 2), (3.9, 1.), 3.0))
        self.route = p.start()
        self.addCleanup(p.stop)

    def tick(self, n, previous=2, claim=False):
        a = self.a
        if claim:
            a.instance_store.report_claims.append(n-1)
        obs = NS(episode_id='a', step_count=n, previous_action=previous, max_steps=100)
        fr.before(a, obs)
        a._low_map.last_step = a._done_tick = n
        if a._va_job and n >= a._va_job['deadline']:
            a._va_step(obs)
        return a._ae_drive(obs)

    def test_archive_report_then_fresh_route(self):
        a = self.a
        queues = a._inbox, a._cue_ready_instances
        self.assertIsNone(self.tick(10))
        self.assertIsNone(self.tick(14))
        self.assertIsNone(a._va_job)
        self.assertIsNone(self.tick(15, 6))
        self.assertIsNone(self.tick(16, 2, True))
        self.route.assert_not_called()
        a._low_pose = (2., 1., 0.)
        self.assertEqual(self.tick(17, 6, True), 1)
        self.assertEqual(a._va_job['start'], (2., 1.))
        self.assertEqual(a._va_job['used'], 1)
        self.assertEqual(self.tick(18, 1), 2)
        self.route.assert_called_once()
        self.assertIs(a._inbox, queues[0])
        self.assertIs(a._cue_ready_instances, queues[1])
        self.assertFalse(a._door_idle())
        log = [row['event'] for row in a._floor_resume_events]
        self.assertIn('floor_resume_archived', log)
        self.assertIn('floor_resume_executed', log)

    def test_unexpired_interruption_on_cooldown(self):
        self.a._instance_plan_failures.clear()
        self.a._inbox[8]['wait'] = 20
        self.assertEqual(self.tick(11, 6, True), 1)

    def test_fresh_work_and_review_win(self):
        a = self.a
        self.tick(14)
        a._inbox[9] = dict(at=16, wait=-1, attempts=0)
        self.assertIsNone(self.tick(16, 6, True))
        del a._inbox[9]
        a._active_review = dict(active=True)
        self.assertIsNone(self.tick(17))
        a._active_review = None
        a.protected = True
        self.assertIsNone(self.tick(18))
        self.route.assert_not_called()
        a.protected = False
        self.assertEqual(self.tick(19), 1)

    def test_untried_old_work_wins(self):
        self.tick(14)
        self.a._instance_plan_failures.clear()
        self.assertIsNone(self.tick(16, 6, True))
        self.route.assert_not_called()

    def test_different_room(self):
        self.tick(14)
        self.a._er_room += 1
        self.assertIsNone(self.tick(16, 6, True))
        self.route.assert_not_called()

    def test_late_native_close_cannot_transfer_point(self):
        self.tick(10)
        self.a._area_cut += 1
        self.tick(11)
        self.tick(14)
        self.assertIsNone(self.tick(16, 6, True))
        self.route.assert_not_called()

    def test_unsupported_approach_stays_native(self):
        self.a._va_job['kind'] = 'visual_bearing'
        self.a._inbox.clear()
        self.a._cue_ready_instances.clear()
        self.assertEqual(self.tick(11, 6, True), 3)
        self.route.assert_not_called()
        self.assertEqual(self.a._floor_resume_events, [])

    def test_native_veto(self):
        self.tick(14)
        self.a.blocked = True
        self.assertIsNone(self.tick(16, 6, True))
        self.assertIsNone(self.a._fr_saved)
        self.assertEqual(self.a._floor_resume_events[-1]['reason'], 'blocked_before_move')

    def test_no_route_no_side_effects(self):
        self.tick(14)
        self.route.return_value = None
        self.assertIsNone(self.tick(16, 6, True))
        self.assertEqual(self.a.freed, 0)
        self.assertIsNone(self.a._va_job)

    def test_never_started(self):
        self.a._va_job['used'] = 0
        self.tick(14)
        self.assertIsNone(self.tick(16, 6, True))
        self.route.assert_not_called()
        self.assertEqual(self.a._floor_resume_events, [])


if __name__ == '__main__':
    unittest.main()
