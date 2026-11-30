import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from decision.prompts import build_decision_prompt
from advisory_prompt_agent import NativeAdvisoryPromptAgent
from check_native import build


def main():
    with TemporaryDirectory() as folder:
        a=build(NativeAdvisoryPromptAgent,Path(folder));obs=SimpleNamespace(step_count=70)
        a._reported_count=1
        a._ledger.add(1,0,[],None)
        a._reviewed_claims.add(1)
        a._report_note(obs,stage="independent_source_review",instance=11,reason="clipped_narrow_single_source_class_doubt")
        orig={"task":{"goal":"Find a clock","mode":"many","found":1,"expected":2}}
        assert "report_evidence_review" not in a._annotate_report_review(orig,obs)
        obs.step_count=71
        state=a._annotate_report_review(orig,obs)
        assert "report_evidence_review" not in orig and state["task"]["found"]==1
        real_text=build_decision_prompt("world_state_updated",state,max_tool_rounds=6)
        assert "clipped_narrow_single_source_class_doubt" in real_text
        assert "report_evidence_review" in a._annotate_report_review(orig,obs)
        assert a.continuation_quota(obs)=={"confirmed":1,"pending":0}
        obs.step_count+=1
        assert "report_evidence_review" not in a._annotate_report_review(orig,obs)
        assert a._review_hint is None
        summary={"original_claims_sent":1,"quota_after_weak_signal":a.continuation_quota(obs),
            "native_prompt_contains_advisory":True,"separate_next_decisions_prompted":1,"lifetime_cap_in_actions":32}
    target=Path(__file__).with_name("prompt_interface.json")
    target.write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":main()
