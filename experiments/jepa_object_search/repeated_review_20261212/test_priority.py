"""Synthetic tests of the handoff between exploration and revisiting."""
from types import SimpleNamespace
import unittest

from enable_review import enable
from repeated_review import PENDING_STEPS, RepeatedReview


class Route:
    def _explore_action(self, obs):
        self.route_calls += 1
        return 3

    def _record_and_update(self, obs, action):
        return action

    def _route_log(self, obs, event, **fields):
        self.logged.append(event)


class TestAgent(RepeatedReview, Route):
    def __init__(self, obs):
        self.instance_store = object()
        self._repeat_state(obs)
        self._repeat_pending.append({"until": obs.step_count + PENDING_STEPS})
        self.route_calls = 0
        self.logged, self.offers = [], []
        self._p_flag, self._p_event = True, obs.step_count - 1

    def _repeat_action(self, obs, native, *, borrow=False):
        self.offers.append((native, borrow))
        return native if borrow else 1


class TestHandoff(unittest.TestCase):
    def setUp(self):
        self.obs = SimpleNamespace(step_count=20, episode_id="synthetic", goal_text="objects")
        self.agent = TestAgent(self.obs)

    def test_transfer_shares_camera_but_not_action(self):
        a = self.agent
        move = a._explore_action(self.obs)
        self.assertEqual((move, a.route_calls, a.offers), (3, 1, []))
        self.assertIn("repeated_review_yield_exit_priority", a.logged)
        self.assertEqual(a._record_and_update(self.obs, move), 3)
        self.assertEqual(a.offers, [(3, True)])

    def test_exit_signal_is_scoped_to_room_and_time(self):
        t = self.obs.step_count
        for stamp, room_start, expected in [
            (t - PENDING_STEPS, 0, 3),
            (t - PENDING_STEPS - 1, 0, 1),
            (t - 2, t - 1, 1),
            (t + 1, 0, 1),
        ]:
            with self.subTest(stamp=stamp, room_start=room_start):
                self.agent._p_event, self.agent._area_cut = stamp, room_start
                self.assertEqual(self.agent._explore_action(self.obs), expected)

    def test_agent_without_frame_binding_stays_native(self):
        a = Route()
        previous = type(a)
        self.assertIn("_bind_source_bundle", enable(a))
        self.assertIs(type(a), previous)
        self.assertEqual(vars(a), {})

    def test_attach_once_when_interfaces_are_available(self):
        class Capable(Route):
            def _store_relook_hint(self): pass
            def _hint_pool(self): pass
            def _bind_source_bundle(self): pass
            def _attach_exact_route_frame(self): pass
            def _handoff_retained_frame(self): pass

        a = Capable()
        self.assertEqual(enable(a), [])
        self.assertIsInstance(a, RepeatedReview)
        first = type(a)
        self.assertEqual(enable(a), [])
        self.assertIs(type(a), first)


if __name__ == "__main__":
    unittest.main()
