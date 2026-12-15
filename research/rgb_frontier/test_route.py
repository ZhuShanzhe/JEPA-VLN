"""Offline contract tests. No dataset, network or checkpoints needed."""
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
import math
import numpy as np

from route import Episode, RouteOnly, local_grid, rank


class Input:
    rgb = np.zeros((6, 8, 4), np.uint8)
    target_mode = "many"
    goal_text, goal_type, target_count = "Find two objects", "description", 2
    step_count, max_steps, previous_action = 0, 800, None

    def __getattr__(self, name):
        raise AssertionError("Unexpected read of " + name)


def example():
    grid = NS(origin=(-2., -2.), res=.125, free=np.ones((32, 32), bool),
              obstacle=np.zeros((32, 32), bool))
    rows = [dict(scale=1., path=[(0., 0.), xy]) for xy in [(2., 0.), (0., 2.)]]
    return NS(_frontier_grid=grid, _frontier_pose=(0., 0., 0.), _frontier_scale=1.,
              _last_frontier_step=0, reach_m=.25, _last_frontier_clusters=rows)


def nominal(path, pose, scale, reach, left):
    return ((1, 1, 1) if path[-1][0] > 0 else (2, 2, 2, 1))[:left]


class Contract(TestCase):
    def setUp(self):
        self.obs = Episode().take(Input())
        self.original = NS(action="GOTO_FRONTIER", validation="ok", target_id="f0")
        self.host = example()

    def test_positive_selection(self):
        self.assertEqual(self.obs.rgb.shape, (6, 8, 3))
        self.obs.rgb[0, 0] = 1
        self.assertFalse(Input.rgb.any())
        for name in ("gps", "compass", "depth", "extras", "scene_id", "agent_position",
                     "target_object_ids", "target_view_points", "success"):
            self.assertFalse(hasattr(self.obs, name))

    def test_goal_and_counter(self):
        ep = Episode()
        ep.take(Input())
        ep.commit(1)
        r = Input()
        with self.assertRaises(ValueError):
            ep.take(r)
        r.previous_action, r.step_count = 1, 1
        r.goal_text, r.target_count = "post-action feedback", 41
        self.assertEqual((ep.take(r).goal_text, ep.take(r).target_count), ("Find two objects", 2))
        r.max_steps = 300
        with self.assertRaises(ValueError):
            ep.take(r)
        for value in (7, 9, -1, True, 2.5):
            with self.assertRaises(ValueError):
                ep.commit(value)

    def test_coordinates(self):
        grid = self.host._frontier_grid
        grid.obstacle[16, 20] = True
        tile = local_grid(grid, (0, 0, 0), 1)
        self.assertEqual((tile[68, 64], tile[64, 68], tile[0, 0]), (2, 1, 0))
        tile = local_grid(grid, (0, 0, math.pi/2), 2)
        self.assertEqual(tile[64, 72], 2)

    @patch("route.forecast", nominal)
    def test_paired_inputs(self):
        calls = []
        def score(image, grid, plans):
            calls.append((image.tobytes(), grid.tobytes(), plans))
            return [0, 1]
        for arm in ("shadow", "jepa", "direct"):
            result, entry = rank(self.host, self.obs, self.original, score, arm)
            self.assertEqual(result.target_id, "f0" if arm == "shadow" else "f1")
            self.assertEqual(entry["suggested"], "f1")
            self.assertEqual(self.original.target_id, "f0")
        self.assertTrue(len(calls) == 3 and len(set(calls)) == 1)
        tie, _ = rank(self.host, self.obs, self.original, lambda *a: [1, 1], "jepa")
        self.assertEqual(tie.target_id, "f0")
        with self.assertRaises(ValueError):
            rank(self.host, self.obs, self.original, lambda *a: [0, np.nan], "direct")

    def test_unrelated_actions_unchanged(self):
        for label in ("GOTO_INSTANCE", "REPORT_FOUND", "START_ADJUST", "TURN_LEFT", "FINISH"):
            self.original.action = label
            self.assertIs(rank(self.host, self.obs, self.original, None, "jepa")[0], self.original)
        self.original.action, self.original.validation = "GOTO_FRONTIER", "fallback"
        self.assertIs(rank(self.host, self.obs, self.original, None, "jepa")[0], self.original)

    @patch("route.forecast", nominal)
    def test_stale_and_short_plans(self):
        for step, snap, reason in [(0, -1, "stale_snapshot"), (799, 799, "no_distinct_motion")]:
            self.host._last_frontier_step = snap
            obs = NS(step_count=step, max_steps=800)
            _, log = rank(self.host, obs, self.original, None, "direct")
            self.assertEqual(log["bypass"], reason)
        self.host._last_frontier_clusters.pop()
        self.assertEqual(rank(self.host, self.obs, self.original, None, "jepa")[1]["bypass"],
                         "no_alternative")

    @patch("route.forecast", nominal)
    def test_reused_frontier_ids_do_not_relabel_routes(self):
        host = RouteOnly()
        host.__dict__.update(vars(self.host))
        def update(*args):
            host._last_frontier_clusters = host._last_frontier_clusters[::-1]
            return self.original
        events = []
        host._current = self.obs
        host.decision_loop = NS(decide=update)
        host.bind("jepa", None, events.append)
        menu = {"frontiers": [{"id": "f0"}, {"id": "f1"}]}
        self.assertIs(host.decision_loop.decide("explore", menu), self.original)
        self.assertEqual(events[0]["bypass"], "changed_menu")

    @patch("route.forecast", nominal)
    def test_attach_and_quarantine(self):
        menu = {"frontiers": [{"id": "f0"}, {"id": "f1"}]}
        class Native:
            def act(native, ob):
                try:
                    native.decision_loop.decide("explore", menu)
                except ValueError:
                    pass
                return 1
        class Policy(RouteOnly, Native):
            pose_free, scale_source, oracle_geometry = True, "ruler", False
        agent = Policy()
        agent.__dict__.update(vars(self.host))
        agent.decision_loop = NS(decide=lambda *a: self.original)
        agent.bind("jepa", lambda *a: [0, np.nan], lambda entry: None)
        with self.assertRaises(RuntimeError):
            agent.act(Input())
        self.assertEqual(agent.visible.steps, 0)
        agent.pose_free = False
        with self.assertRaises(RuntimeError):
            agent.act(Input())


if __name__ == "__main__":
    main()
