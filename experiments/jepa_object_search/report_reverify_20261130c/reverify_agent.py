"""Experimental pre-report hook. Native report records are created only when the official action is emitted."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/"claim_identity_20261130c"),str(ROOT/"claim_visual_20261130c"),
              str(ROOT/"explore_continue_20261130")]
from claim_identity import ClaimIdentityGate,candidate_from_native
from localized import LocalizedVisualVerifier
from subquota_agent import ContinuedSearchAgent,NativeContinuedSearchAgent


class ReportReverifyMixin:
    max_review_actions=6

    def _review_init(self):
        self._rr_identity=ClaimIdentityGate()
        self._rr_active=None
        self._rr_pending={}
        self._rr_step=None
        if not hasattr(self,"_rr_visual"):self._rr_visual=LocalizedVisualVerifier()

    def _nav_reset_state(self):
        super()._nav_reset_state()
        self._review_init()

    def _rr_note(self,obs,iid,status,reason):
        if getattr(self,"output_dir",None):
            try:
                with (Path(self.output_dir)/"report_reverify.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=int(obs.step_count),iid=iid,status=status,reason=reason))+"\n")
            except OSError:
                pass

    def _review_feedback(self,obs):
        if not hasattr(self,"_rr_identity"):self._review_init()
        t=int(obs.step_count)
        if self._rr_step==t:return
        prev=getattr(obs,"previous_action",None)
        contiguous=self._rr_step is not None and self._rr_step+1==t
        self._rr_identity.note_action(prev if contiguous else None)
        self._rr_step=t
        s=self._rr_pending.get(self._rr_active)
        if not s:return
        if not contiguous or prev!=s["last_action"] or prev not in (2,3) or self._last_motion_failed:
            s.update(yaw=0.,seen=[])
        else:
            s["yaw"]+=30 if prev==2 else -30

    def _feed_frame(self,observation):
        value=super()._feed_frame(observation)
        self._review_feedback(observation)
        return value

    def _report_found(self,instance_id=None):
        obs=self._last_observation
        if obs is None:return super()._report_found(instance_id)
        self._review_feedback(obs)
        n=self.instance_store.get(instance_id)
        if n is None or n.reported:return super()._report_found(instance_id)
        if self.target_instance_id!=n.iid:
            distance=self._instance_distance_m(n)
            if distance is None or distance>self.report_near_dist_m:return super()._report_found(instance_id)
        return self._review(n,obs)

    def _resume_exploration(self,n,obs):
        self._scanning=False
        self._rr_active=None
        p=self._rr_pending.get(n.iid)
        if p is not None:p.update(seen=[],yaw=0.,last_action=None)
        if self.mode=="nav" and self.target_instance_id not in (None,n.iid):
            act,arrived,stuck=self._nav_action(obs)
            if act is not None and not stuck and not arrived:return act
        return self._autonomous_explore_action(obs)

    def _review(self,n,obs):
        c=candidate_from_native(self,obs,n)
        identity=self._rr_identity.assess(c)
        s=self._rr_pending.get(n.iid)
        if s is not None and self._rr_active!=n.iid:
            s.update(seen=[],yaw=0.)
        visual=self._rr_visual.assess(self,obs,n,pending=bool(s and s["visual_pending"]),
                          yaw_deg=s["yaw"] if s else 0.,previous=s["seen"] if s else ())
        unfinished_identity=identity["decision"] in ("reobserve","duplicate")
        unfinished_visual=(visual["decision"]=="reobserve" or bool(visual.get("required")) or
                           bool(s and s["visual_pending"] and visual["decision"]!="verified"))
        if not unfinished_identity and not unfinished_visual:
            act=super()._report_found(n.iid)
            if act==6:
                self._rr_identity.record_sent(c)
                self._rr_pending.pop(n.iid,None)
                if self._rr_active==n.iid:self._rr_active=None;self._scanning=False
                self._rr_note(obs,n.iid,"official_report_sent",visual["decision"])
            return act
        frames={r["frame"] for r in c["sources"]}
        if s is None:
            s=dict(actions=0,yaw=0.,seen=[],last_action=None,registered_frames=set(),visual_pending=False)
            self._rr_pending[n.iid]=s
        elif frames-s["registered_frames"] and s["actions"]>=self.max_review_actions:
            # Another box or observation ID in a previously checked keyframe does
            # not buy another six actions. A new native keyframe can start a review.
            s.update(actions=0,seen=[],yaw=0.)
        s["registered_frames"].update(frames)
        s["seen"].extend(visual["witnesses"])
        s["visual_pending"]=bool(unfinished_visual)
        why=identity["reason"] if unfinished_identity else visual["reason"]
        self._rr_note(obs,n.iid,"awaiting_evidence",why)
        self._stamp_pending_outcome("pending:source_recheck","No report sent. Inspect independent evidence or continue searching other instances.")
        if (s["actions"]>=self.max_review_actions or int(obs.step_count)+1>=int(obs.max_steps) or
            (self.mode=="nav" and self.target_instance_id not in (None,n.iid))):
            return self._resume_exploration(n,obs)
        self._rr_active=n.iid
        self._scanning=True
        if self.mode=="reported":self.mode="explore"
        hook=getattr(self,"_verification_view_action",None)
        candidate_action=hook(obs,n) if callable(hook) else None
        action=candidate_action if candidate_action in (1,2,3) else 2
        s["last_action"]=action;s["actions"]+=1
        return action

    def _handle_scan(self,observation):
        if getattr(self,"_rr_active",None) is None:return super()._handle_scan(observation)
        n=self.instance_store.get(self._rr_active)
        if n is None or n.reported:
            self._rr_active=None;self._scanning=False
            return self._autonomous_explore_action(observation)
        if self.target_instance_id!=n.iid:
            distance=self._instance_distance_m(n)
            if distance is None or distance>self.report_near_dist_m:return self._resume_exploration(n,observation)
        return self._review(n,observation)


class NativeReverifiedSearchAgent(ReportReverifyMixin,NativeContinuedSearchAgent):
    pass


class ReverifiedSearchAgent(ReportReverifyMixin,ContinuedSearchAgent):
    pass
