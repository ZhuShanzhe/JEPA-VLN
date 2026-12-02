"""Targeted checks for identity ambiguity and the native reporting boundary."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from jepa_door_agent import JepaDoorAgent
from door_agent import InstanceEvidenceAgent


def candidate(x, color="yes"):
    return {"white": color, "point": np.array([x, 0, 0])}


def check_matching(agent):
    obs = object()
    first, current = SimpleNamespace(step=164), SimpleNamespace(step=174)
    a, b = candidate(0), candidate(0.8)
    current_rows = [candidate(0.1), candidate(0.9)]
    scores = {id(a): [.96, .49], id(b): [.47, .92]}
    agent._score = lambda _frame, row, *_rest: {"scores": scores[id(row)], "threshold": .830586}

    def selected():
        return [hit[0] for hit in agent._match_frame(obs, first, [a, b], None, current, current_rows, None, 1.0)]

    assert selected() == [0, 1]
    a["white"] = "uncertain"
    assert selected() == [0, 1]
    current_rows[0]["white"] = "uncertain"
    assert selected() == [1]
    current_rows[0]["white"] = "no"
    assert selected() == [1]
    current_rows[0]["white"] = "yes"
    current_rows[0]["point"] = np.array([1.4, 0, 0])
    assert selected() == [1]
    current_rows[0]["point"] = np.array([.1, 0, 0])
    scores[id(a)] = [.96, .93]
    assert selected() == []


def check_reporting(agent):
    node = SimpleNamespace(iid=5)
    agent._door_confirmed = {5: 161}
    agent._jepa_reference = {}
    agent._jepa_report_cache = {}
    agent.instance_store = SimpleNamespace(get=lambda _: node)
    agent._last_observation = SimpleNamespace(step_count=174)
    agent._refresh_cues = lambda _: None
    agent._stamp_pending_outcome = lambda *args: None
    agent._inspect = lambda *args, **kwargs: 3
    agent.report_near_dist_m = .9
    agent._instance_distance_m = lambda _: .4
    with patch.object(InstanceEvidenceAgent, "_report_found", return_value=6) as native:
        assert agent._report_found(5) == 3 and not native.called
        agent._jepa_reference[5] = (None, None, None)
        agent._verify_current = lambda *_: (False, "ambiguous")
        assert agent._report_found(5) == 3 and not native.called
        agent._last_observation.step_count += 1
        agent._verify_current = lambda *_: (True, "same_live_door")
        assert agent._report_found(5) == 6
        native.assert_called_once_with(5)


if __name__ == "__main__":
    agent = object.__new__(JepaDoorAgent)
    agent._door_event = lambda *args, **kwargs: None
    check_matching(agent)
    check_reporting(agent)
    print("passed: semantic veto, spatial veto, assignment ambiguity, and native report hold/handoff")
