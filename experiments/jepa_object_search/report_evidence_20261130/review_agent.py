"""Independent-source advisory in the original MOST-Nav report hook."""
from report_agent import ReportEvidenceMixin,NativeReportEvidenceAgent,ReportEvidenceAgent
from identity_evidence import category
from review_signal import capture,reason


class IndependentReviewMixin:
    def _clear_report_evidence(self):
        super()._clear_report_evidence()
        self._prior_report_poses=[]
        self._reviewed_claims=set()

    def _report_found(self,instance_id=None):
        obs=self._last_observation
        if obs is None:return super()._report_found(instance_id)
        self._station_at(obs)
        node=self.instance_store.get(instance_id)
        if node is None or node.reported:return super()._report_found(instance_id)
        decision=next((d for d in reversed(self._paper_decisions) if d.get("step")==int(obs.step_count)),None)
        raw=[self.instance_store.observations.get(x) for x in node.observation_ids]
        rec=[o.as_dict() if o else None for o in raw]
        label=category(getattr(obs,"goal_text",None))
        src=[self._source(o,label) for o in raw] if len(raw)==1 else []
        sig=reason(rec,[s for s in src if s is not None],decision,self._prior_report_poses,node.iid)
        action=super()._report_found(instance_id)
        if action==6:
            self._prior_report_poses.append((node.iid,capture(decision)))
            self._report_note(obs,stage="independent_source_review",instance=node.iid,reason=sig)
            if sig:
                self._reviewed_claims.add(node.report_claim_id)
                self._log_event(f"Claim {node.report_claim_id} needs an independent view: {sig}. Keep nearby instances separately available.")
        return action

    def continuation_quota(self,obs):
        if not hasattr(self,"_ledger"):self._clear_report_evidence()
        disputed={r["claim"] for r in self._ledger.sent if r["reason"] in
            ("unchanged_report_site","registered_crop_and_context_repeat")}
        disputed.update(self._reviewed_claims)
        return dict(confirmed=max(0,self._reported_count-len(disputed)),pending=len(disputed))


class NativeIndependentReviewAgent(IndependentReviewMixin,NativeReportEvidenceAgent):
    pass


class IndependentReviewAgent(IndependentReviewMixin,ReportEvidenceAgent):
    pass
