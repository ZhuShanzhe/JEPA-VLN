"""Check that an unmatched large positive door becomes a review target."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

from run_second_view import SecondViewAgent, UncappedDoorAgent


if __name__ == "__main__":
    agent = object.__new__(SecondViewAgent)
    agent._white_seeds = set()
    agent._pending_door_color = None
    agent._door_event = Mock()
    group = SimpleNamespace(plan=object())
    source = SimpleNamespace(frame=3, step=20)
    obs = SimpleNamespace(step_count=21)
    row = {"white": "uncertain", "native": {"bbox": (262, 0, 518, 518)}}
    pose = (0., 0., 0.)
    with patch.object(UncappedDoorAgent, "_match_remembered_white", return_value=[]):
        assert agent._match_remembered_white(obs, group, source, [row], pose, 1.) == []
        assert agent._pending_door_color is None
        row["white"] = "yes"
        assert agent._match_remembered_white(obs, group, source, [row], pose, 1.) == []
    assert agent._pending_door_color.references == ((source, row, pose),)
    assert group.plan is None
    agent._door_event.assert_called_once()
    print("passed: focused re-observation starts only from the supported positive near view")
