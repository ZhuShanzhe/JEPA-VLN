"""Replay accepted claim sites through both arms with real online RGB inputs and native accounting."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from controlled_agent import MatchedTurnAgent, SharedClaimAgent, TracedOpeningAndVerificationAgent
sys.path.insert(0, str(ROOT / "report_reverify_20261130c"))
from check_native import host, restore
from localized import LocalizedVisualVerifier
from agents.instance_store import ObservationRecord
from replay import ADAPTED, NATIVE, PANEL, RT, read


def trial(arm, receipt, output, verifier):
    original, path, ep = host(receipt, output, verifier)
    agent = object.__new__(arm)
    agent.__dict__.update(original.__dict__)
    agent._review_init()
    # The report sites retain archived images; a live metric mapper is not reattached in this test.
    agent.episode_id = ep["episode_id"]
    agent._last_feed_info = {}
    agent._target_mode = "many"
    agent.vlm = SimpleNamespace(encode_rgb=lambda arr:tuple(arr.shape))
    trace = ep["paper"]["agent_trace"]
    claims = trace["final_memory"]["report_claims"]
    motions = [json.loads(s) for s in (path.parent / "agent/action_trace.jsonl").read_bytes().splitlines()]
    steps = ep["paper"]["steps"]
    events = []
    try:
        for claim in claims:
            t = claim["step"]
            # Install only sensor and estimated-map history available before dispatch.
            prefix = [m for m in motions if m["step"] < t]
            (output / "action_trace.jsonl").write_text("".join(json.dumps(m)+"\n" for m in prefix))
            agent._paper_decisions = [d for d in trace["decisions"] if d["step"] < t]
            last = events[-1]["step"] if events else -1
            for step in range(last + 1, t):
                agent._review_feedback(SimpleNamespace(step_count=step, previous_action=steps[step-1]["action"] if step else None))
            obs = restore(agent, path, ep, claim, steps[t-1]["action"] if t else None)
            for r in trace["observations"]:
                if r["step"] <= t:
                    i = r["observation_id"]
                    agent.instance_store.observations[i] = ObservationRecord(
                        i,r["point"],text=r["text"],frame_id=r["frame_id"],step=r["step"],
                        candidate_id=r["candidate_id"],pixel=r["pixel"],bbox=r["bbox"])
            before = agent._reported_count
            agent._last_frontier_step = t
            upper = {}
            def archived_decision(self, obs, event, images, state_fn):
                state,_ = state_fn()
                upper["warning"] = bool(state.get("visual_claim_review"))
                upper["crop"] = any(k=="registered_candidate_crop" for k,_ in (images or []))
                action = self._execute_decider_result(obs,SimpleNamespace(action="REPORT_FOUND",target_id=claim["instance_id"]),event)
                return None,action
            with patch.object(TracedOpeningAndVerificationAgent,"_decider_next",archived_decision):
                _,action = agent._decider_next(obs,"arrival",[],lambda:({},None))
            action=int(action)
            assert agent._reported_count == len(agent.instance_store.report_claims) == before + int(action == 6)
            assert agent._should_finish(obs) == (agent._reported_count >= ep["required_target_count"])
            events.append(dict(step=t,action=action,ledger=agent._reported_count,**upper,
                               could_finish=bool(agent._should_finish(obs))))
            # After a held report, subsequent historical opportunities are counterfactual.
            # Stop rather than supply images/actions from the old future.
            if action != 6:
                assert agent._rr_active == claim["instance_id"]
                break
        return events
    finally:
        agent._control_vision.close()


def main():
    batch = RT / "pilots/opening_verify_first2_20261130c/comparison/accepted/second"
    panel = {r["ordinal"]: r["episode_id"]+".json" for r in read(PANEL)["rows"]}
    sites = {"new_clock":batch/panel[1],"new_mirror":batch/panel[21],"previous_mirror":ADAPTED/panel[21],
             "original_clock":NATIVE/panel[1],"previous_painting":ADAPTED/panel[14]}
    verifier = LocalizedVisualVerifier()
    output = {}
    try:
        for arm in (MatchedTurnAgent, SharedClaimAgent):
            cases = {}
            for name, receipt in sites.items():
                with tempfile.TemporaryDirectory() as tmp:
                    cases[name] = trial(arm, receipt, Path(tmp), verifier)
            output[arm.__name__] = cases
        assert output["MatchedTurnAgent"] == output["SharedClaimAgent"]
        flags = {name:[r["action"]==6 for r in rows] for name,rows in cases.items()}
        (HERE/"dispatch.json").write_text(json.dumps(output,indent=2)+"\n")
        assert flags["new_clock"] == [True,False] and flags["new_mirror"] == [True]
        assert cases["new_mirror"][0]["warning"] and cases["new_mirror"][0]["crop"]
        assert not cases["new_clock"][-1]["could_finish"] and flags["previous_painting"]==[True]
        print(json.dumps(flags))
    finally:
        verifier.close()


if __name__ == "__main__":
    main()
