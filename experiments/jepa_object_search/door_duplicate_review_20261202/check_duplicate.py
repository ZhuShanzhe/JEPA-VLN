"""Check that automatic registration closes native reviews without bypassing the ledger."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

from duplicate_agent import ColorRevisitAgent, DuplicateReviewAgent, verdict_for


def verdict_validation():
    assert verdict_for({"decision": "NEW", "duplicate_of": None}, [5], True) == ("NEW", None)
    assert verdict_for({"decision": "NEW", "duplicate_of": None}, [5], False) is None
    assert verdict_for({"decision": "DUPLICATE", "duplicate_of": 77}, [5], True) is None
    assert verdict_for({"decision": "DUPLICATE", "duplicate_of": 5}, [5], True) == ("DUPLICATE", 5)
    assert verdict_for({"decision": "UNCERTAIN", "duplicate_of": 5}, [5], True) is None
    assert verdict_for({"decision": "DUPLICATE", "duplicate_of": True}, [1], True) is None


def handoff(decision, target, reported):
    agent = object.__new__(DuplicateReviewAgent)
    source = SimpleNamespace(step=176, frame=123)
    row = {"native": {"candidate_id": "new"}}
    obs = SimpleNamespace(step_count=176, episode_id="synthetic", goal_text="white door")
    original = SimpleNamespace(candidate_id="new", oid=4)
    agent._last_observation = obs
    agent._door_reviews = {}
    agent._door_confirmed = {}
    agent._jepa_reference = {}
    agent._jepa_pose = {source.frame: (0., 0., 0.)}
    agent._door_event = Mock()
    agent.instance_store = SimpleNamespace(get_observation=lambda oid: original if oid == 4 else None)
    agent._dup_ledger = {4: {"neighbors": [{"instance_id": 5}]}}
    agent._marked_instance = Mock(return_value=b"marked existing door")
    agent.vlm = SimpleNamespace(
        set_trace_context=Mock(),
        chat_json=Mock(return_value={"decision": decision, "duplicate_of": target}),
    )
    iid = 5 if reported else 6
    resolved = {"instance_id": iid, "observation_id": 4, "reported": reported,
                "resolved": "duplicate" if reported else "new"}

    def native(_, oid, decision, duplicate_of=None, text=""):
        assert (oid, decision, duplicate_of) == (4, agent.vlm.chat_json.return_value["decision"], target)
        agent._dup_ledger.pop(oid)
        return resolved

    receipt = {"instances": [], "duplicate_review": [{"observation_id": 4}],
               "_tool_images": [("dup_new_obs4", b"marked candidate")]}
    with patch.object(ColorRevisitAgent, "_tool_resolve_duplicate", native):
        registrations = agent._door_commit_receipt(obs, source, [row], receipt)
    assert not agent._dup_ledger and not agent._door_reviews
    assert [label for label, _ in agent.vlm.chat_json.call_args.kwargs["images"]] == [
        "candidate_door", "existing_door_5"]
    if reported:
        assert not registrations and not agent._door_confirmed
    else:
        assert registrations == [resolved] and iid in agent._door_confirmed
        assert agent._jepa_reference[iid] == (source, row, agent._jepa_pose[source.frame])


if __name__ == "__main__":
    verdict_validation()
    handoff("NEW", None, False)
    handoff("DUPLICATE", 5, True)
    print("passed: valid verdicts, incomplete evidence hold, new registration, and previously reported merge")
