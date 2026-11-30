"""Optional claim evidence ledger between a native report request and its official action."""
from pathlib import Path
from collections import OrderedDict
import json
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"most_resume_align_20261130"))
from align_agent import AlignedRevisitAgent
from agents.nav_agent import NavAgent
from identity_evidence import ClaimLedger,make_source,category
from semantic_channel import SemanticChannel


class ReportEvidenceMixin:
    recheck_before_report=False

    def _clear_report_evidence(self):
        self._ledger=ClaimLedger()
        self._station=0
        self._last_evidence_step=None
        self._source_cache=OrderedDict()
        self._rechecked=set()

    def _nav_reset_state(self):
        super()._nav_reset_state()
        self._clear_report_evidence()

    def _station_at(self,obs):
        if not hasattr(self,"_ledger"):self._clear_report_evidence()
        step=int(obs.step_count)
        if self._last_evidence_step!=step:
            if self._last_evidence_step is not None and (
                    step!=self._last_evidence_step+1 or getattr(obs,"previous_action",None) in (None,1)):
                self._station+=1
            self._last_evidence_step=step
        return self._station

    def _feed_frame(self,obs):
        self._station_at(obs)
        return super()._feed_frame(obs)

    def _source(self,record,label):
        if record is None or record.frame_id is None or record.bbox is None:return None
        key=(int(record.frame_id),tuple(record.bbox),label)
        if key in self._source_cache:return self._source_cache[key]
        try:
            meta,jpeg=self.client.get_frame_image(key[0])
            if not meta.get("found") or not jpeg:return None
            bgr=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:return None
            if not hasattr(self,"_report_semantic"):self._report_semantic=SemanticChannel()
            src=make_source(key[0],key[1],cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),label,self._report_semantic.score)
        except (OSError,ValueError,cv2.error,ConnectionError,TimeoutError):
            return None
        self._source_cache[key]=src
        if len(self._source_cache)>64:self._source_cache.popitem(last=False)
        return src

    def _report_note(self,obs,**event):
        if getattr(self,"output_dir",None):
            try:
                with (Path(self.output_dir)/"report_evidence.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=int(obs.step_count),**event))+"\n")
            except OSError:pass

    def continuation_quota(self,obs):
        if not hasattr(self,"_ledger"):self._clear_report_evidence()
        return self._ledger.quota(getattr(self,"_reported_count",0))

    def _report_found(self,instance_id=None):
        obs=self._last_observation
        if obs is None:return super()._report_found(instance_id)
        station=self._station_at(obs)
        node=self.instance_store.get(instance_id)
        if node is None or node.reported:return super()._report_found(instance_id)
        goal_index=self._instance_goal_index.get(node.iid)
        label=category(getattr(obs,"goal_text",None))
        ids=list(node.observation_ids)
        records=[self._source(self.instance_store.observations.get(oid),label) for oid in ids]
        available=[s for s in records if s is not None]
        reason=self._ledger.assess(available,station,goal_index,complete=len(available)==len(ids))
        active=node.iid==self.target_instance_id
        if self.recheck_before_report and reason and node.iid not in self._rechecked:
            distance=None if active else self._instance_distance_m(node)
            budget=getattr(obs,"max_steps",None)
            if (active or (distance is not None and distance<=self.report_near_dist_m)) and (
                    budget is not None and int(obs.step_count)+2<=int(budget)):
                self._rechecked.add(node.iid)
                self._report_note(obs,stage="request_another_view",instance=node.iid,reason=reason)
                self._log_event(f"Report candidate {node.iid} needs a fresh view: {reason}")
                self._stamp_pending_outcome("recheck:report_evidence","Acquire a fresh view, then reconsider this candidate.")
                return 2
        action=super()._report_found(instance_id)
        if action==6:
            self._ledger.add(int(node.report_claim_id),station,available,reason,goal_index)
            self._report_note(obs,stage="native_report_sent",instance=node.iid,reason=reason,
                              sources=len(available),**self.continuation_quota(obs))
        return action


class ReportEvidenceAgent(ReportEvidenceMixin,AlignedRevisitAgent):
    """Emit the native report and track evidence independently."""


class ReportRecheckAgent(ReportEvidenceAgent):
    """Optionally spend one native turn per eligible candidate to request a fresh view."""
    recheck_before_report=True


class NativeReportEvidenceAgent(ReportEvidenceMixin,NavAgent):
    """Unmodified native motion, exploration and reporting, with a shadow ledger."""


class NativeReportRecheckAgent(NativeReportEvidenceAgent):
    recheck_before_report=True
