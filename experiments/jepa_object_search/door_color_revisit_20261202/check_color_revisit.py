"""Exercise alignment, pending conflict, and the unchanged native handoff."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from color_revisit_agent import ColorRevisitAgent
from frame_binding import exact_stride_alignment, same_live_rgb, snapshot_at, vggt_rgb


def test_alignment():
    y, x = np.indices((518, 518))
    image = np.stack([(x % 12 < 6)*200, (y % 12 < 6)*180, (x + y) % 256], axis=-1).astype(np.uint8)
    points = image[::6, ::6].reshape(-1, 3)
    meta = dict(frame_id=9, rows=np.repeat(np.arange(0, 518, 6), 87), colors=points)
    assert np.array_equal(vggt_rgb(image), image)
    assert exact_stride_alignment(meta, image, 6)
    assert not exact_stride_alignment(meta, np.roll(image, 6, axis=0), 6)
    assert not same_live_rgb(np.roll(image, 6, axis=0), image)
    client = SimpleNamespace(last_frame_snapshot_revision={"num_submaps": 2},
                             get_frame_points=lambda stride: [meta, dict(meta)])
    assert snapshot_at(client, 9, client.last_frame_snapshot_revision) is meta
    assert snapshot_at(client, 9, {"num_submaps": 3}) is None


def test_conflict():
    agent = object.__new__(ColorRevisitAgent)
    agent._door_event = Mock()
    agent._pending_door_color = None
    agent._jepa_pose = {}
    agent.client = object()
    old_row = {"white": "yes", "native": {"candidate_id": "old"}}
    row = {"white": "no", "native": {"candidate_id": "new"}, "count": 64, "spread": .12}
    old_pose = (0., 0., 0.)
    pose = (0.4, 0., 0.)
    old = SimpleNamespace(frame=2, step=10, candidates=[old_row])
    new = SimpleNamespace(frame=3, step=12)
    review_obs = SimpleNamespace(step_count=12, previous_action=1)
    group = SimpleNamespace(memory={2: (old, old_pose, {"old"})}, distinct_pair_seen=True, plan=1, start=10)
    agent._match_frame = Mock(return_value=[(0, 0, .85, .30)])
    with patch("color_revisit_agent.measure", return_value=([old_row], "ok")):
        assert not agent._match_remembered_white(review_obs, group, new, [row], pose, 1.)
    assert agent._pending_door_color.references[-1][1] is row and group.plan is None
    review_obs.step_count = 13
    synced = dict(frame_id=4, map_pose=(.6, .25, 0.), scale=1., camera_height=1.3)
    agent._fresh_view = Mock(return_value=None)
    agent._last_motion_failed = False
    agent._review_frame = Mock()
    agent._handoff = Mock(return_value=6)
    assert agent._advance(review_obs) in (2, 3) and not agent._review_frame.called
    agent._fresh_view.return_value = (synced, {}, np.zeros((518, 518, 3)))
    agent._review_frame.return_value = (SimpleNamespace(frame=4, step=13), row, synced["map_pose"], "yes")
    assert agent._advance(review_obs) == 6
    handed_row, = agent._handoff.call_args.args[2]
    assert handed_row["white"] == "yes" and agent._pending_door_color is None


def test_stale_capture_never_verifies_color():
    agent = object.__new__(ColorRevisitAgent)
    agent._door_event = Mock()
    agent._metric_frame = Mock()
    agent._review_current_color = Mock()
    agent._revision_is_current = Mock(return_value=False)
    packet = {"map_revision": {"num_frames": 10}}
    assert agent._review_frame(SimpleNamespace(step_count=12), packet, {}, None, ()) is None
    assert not agent._metric_frame.called and not agent._review_current_color.called


if __name__ == "__main__":
    test_alignment()
    test_conflict()
    test_stale_capture_never_verifies_color()
    print("passed: exact sampling and same-revision binding, conflict retention, and synchronized handoff")
