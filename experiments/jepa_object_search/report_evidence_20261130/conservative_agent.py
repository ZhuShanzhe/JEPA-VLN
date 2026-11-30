"""Station-only continuation candidate. All official report opportunities stay eligible."""
from report_agent import NativeReportEvidenceAgent,ReportEvidenceAgent


class StationQuotaMixin:
    def continuation_quota(self,obs):
        if not hasattr(self,"_ledger"):self._clear_report_evidence()
        pending=sum(r["reason"]=="unchanged_report_site" for r in self._ledger.sent)
        return {"confirmed":max(0,self._reported_count-pending),"pending":pending}


class NativeStationEvidenceAgent(StationQuotaMixin,NativeReportEvidenceAgent):
    pass


class StationEvidenceAgent(StationQuotaMixin,ReportEvidenceAgent):
    pass
