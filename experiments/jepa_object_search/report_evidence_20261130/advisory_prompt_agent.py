"""Bounded prompt-only verification. A doubt never cancels a sent claim or reduces its quota count."""
from conservative_agent import StationQuotaMixin
from review_agent import IndependentReviewMixin
from report_agent import NativeReportEvidenceAgent,ReportEvidenceAgent


class AdvisoryPromptMixin(StationQuotaMixin,IndependentReviewMixin):
    def _clear_report_evidence(self):
        super()._clear_report_evidence()
        self._review_hint=None

    def _report_note(self,obs,**event):
        super()._report_note(obs,**event)
        if event.get("stage")!="independent_source_review" or not event.get("reason"):return
        self._review_hint={"instance":event["instance"],"reason":event["reason"],
                           "registered_at":int(obs.step_count),"displayed_at":None}

    def _annotate_report_review(self,state,obs):
        hint=self._review_hint
        if hint is None:return state
        step=int(obs.step_count)
        if step>hint["registered_at"]+32 or (hint["displayed_at"] is not None and step!=hint["displayed_at"]):
            self._review_hint=None
            return state
        if step<=hint["registered_at"]:return state
        hint["displayed_at"]=step
        state=dict(state)
        state["report_evidence_review"]={
          "reported_instance":hint["instance"],"reason":hint["reason"],
          "guidance":"The report was sent. If a different useful view is available, check target identity and compare nearby reported instances. Keep adjacent distinct candidates eligible. Do not repeat the report solely because of this notice."}
        return state

    def _build_decider_input(self,observation,local_map=False):
        state,image=super()._build_decider_input(observation,local_map=local_map)
        return self._annotate_report_review(state,observation),image


class NativeAdvisoryPromptAgent(AdvisoryPromptMixin,NativeReportEvidenceAgent):
    pass


class AdvisoryPromptAgent(AdvisoryPromptMixin,ReportEvidenceAgent):
    pass
