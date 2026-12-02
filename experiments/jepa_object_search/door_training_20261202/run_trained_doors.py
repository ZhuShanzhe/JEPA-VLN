"""Run the trained retreat and identity heads while retaining the native report gates."""
from pathlib import Path
from hashlib import sha1
import json
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"door_second_view_20261202"))
from run_second_view import SecondViewAgent, branch
from door_agent import InspectionProgress, PairChannel, camera_patch
from jepa_door_agent import measure
from reuse_matcher import FrozenDoorMatcher, MatcherProcess

FINAL_STEP=58


class TunedDoorMatcher(FrozenDoorMatcher):
    def __init__(self):
        self.worker=MatcherProcess(ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python",
                                   ROOT,HERE/"door_jepa.pt","cpu")


class TrainedDoorAgent(SecondViewAgent):
    keep_confirmed_turns=False
    keep_confirmed_translations=False
    require_arrival_review=False

    def _review_init(self):
        super()._review_init()
        self._retreat_target=None
        self._retreat_plan=None
        self._retreat_finished=False
        self._retreat_tried=set()
        self._prefer_whole_leaf=False

    def _match_remembered_white(self,obs,group,source,rows,pose,scale):
        before=self._pending_door_color
        result=super()._match_remembered_white(obs,group,source,rows,pose,scale)
        pending=self._pending_door_color
        if before is None and pending is not None and len(pending.references)==1:
            self._retreat_target=pending
            group.start=int(obs.step_count)
            self._retreat_plan=None
            self._retreat_finished=False
            self._retreat_tried=set()
        return result

    def _score(self,*args):
        if self._retreat_target is None:
            return super()._score(*args)
        if not hasattr(self,"_tuned_door_matcher"):
            self._tuned_door_matcher=TunedDoorMatcher()
            self._tuned_door_cache={}
        old_worker=self.__dict__.get("_jepa_worker")
        old_cache=self._jepa_pair_cache
        self._jepa_worker=self._tuned_door_matcher
        self._jepa_pair_cache=self._tuned_door_cache
        try:
            return super()._score(*args)
        finally:
            if old_worker is None:
                del self._jepa_worker
            else:
                self._jepa_worker=old_worker
            self._jepa_pair_cache=old_cache

    def _next_view(self,obs,group,packet,source,rows,height):
        pending=self._pending_door_color
        if pending is self._retreat_target and pending is not None and not self._retreat_finished:
            action=self._retreat_step(obs,packet,height)
            if action is not None:
                return action
        return super()._next_view(obs,group,packet,source,rows,height)

    def _advance(self,obs):
        if self._retreat_plan is not None and self._pending_door_color is self._retreat_target:
            fresh=self._fresh_view(obs)
            if fresh is not None:
                packet,_,_=fresh
                action=self._retreat_step(obs,packet,packet["camera_height"])
                if action is not None:
                    return action
            else:
                self._retreat_plan=None
                self._door_event(obs,"door_retreat_held",reason="pose_unavailable")
        return super()._advance(obs)

    def _retreat_step(self,obs,packet,height):
        t=int(obs.step_count)
        pending=self._retreat_target
        remaining=min(17,FINAL_STEP-t, int(obs.max_steps)-t-1)
        if remaining<1 or self._last_motion_failed:
            self._retreat_plan=None
            return None
        cells=camera_patch(self,packet)
        if cells is None:
            return None
        source,reference,_=pending.references[-1]
        rows,_=measure(self.client,[reference],packet["scale"])
        cues=self._geometry_inputs(source,rows,packet,height)
        if not cues["anchors"]:
            return None
        epoch=packet["map_revision"]["num_loop_closures"]
        old=self._retreat_plan
        prefix=None if old is None else old.resume(t,obs.previous_action,self._last_motion_failed,
                    packet["map_pose"],packet["scale"],epoch,remaining)
        if self.keep_confirmed_turns and old is not None and prefix is None and old.last_action in (2,3):
            if t==old.step+1 and obs.previous_action==old.last_action and len(old.remaining)<=remaining:
                # Habitat has executed a stationary turn. Translation still requires a fresh footprint check.
                prefix=old.remaining
                self._door_event(obs,"door_retreat_turn_preserved",remaining=len(prefix))
        if self.keep_confirmed_translations and old is not None and prefix is None and old.last_action==1:
            if t==old.step+1 and obs.previous_action==1 and len(old.remaining)<=remaining:
                # Ack is paired with the no-collision check above and fresh native clearance below.
                prefix=old.remaining
                self._door_event(obs,"door_retreat_translation_preserved",remaining=len(prefix))
        if old is not None and prefix==():
            self._retreat_plan=None
            self._retreat_finished=True
            self._door_event(obs,"door_retreat_arrived")
            if self.require_arrival_review:
                # Failed intermediate views cannot consume the review slot of the planned endpoint.
                pending.checked.clear()
                pending.last_check=-1
            return None
        if old is not None and prefix is None:
            self._door_event(obs,"door_retreat_held",reason="pose_or_scale_changed")
            self._retreat_plan=None
        x,y,yaw=packet["map_pose"]
        place=(round(x*packet["scale"],1),round(y*packet["scale"],1),round(yaw,1))
        if prefix is None and place in self._retreat_tried:
            return None
        self._retreat_tried.add(place)
        if not hasattr(self,"_retreat_channel"):
            self._retreat_channel=PairChannel(HERE/"retreat_worker.py")
        plan=self._retreat_channel.infer_pair(dict(packet,cells=cells),cues,
                                                  dict(step=t,remaining=remaining,resume=prefix))
        actions=plan.get("actions",[])
        if not actions or len(actions)>remaining or any(a not in (1,2,3) for a in actions):
            self._retreat_plan=None
            self._door_event(obs,"door_retreat_held",reason=plan.get("reason"),candidates=plan.get("candidates"))
            return None
        action=actions[0]
        self._retreat_plan=InspectionProgress.issued(str(obs.episode_id),0,epoch,t,packet["map_pose"],
                                                    packet["scale"],action,actions[1:])
        if self.mode=="explore" and self._explore_follower is not None:
            self._explore_follower.dead_reckon(action)
            self._rv_explore_motion=(t,action,self._explore_follower)
        self._door_event(obs,"door_retreat_action",action=action,reason=plan["reason"],remaining=len(actions)-1)
        return action

    def _review_frame(self,obs,packet,snapshot,rgb,references):
        previous=self._prefer_whole_leaf
        self._prefer_whole_leaf=self._retreat_target is not None
        try:
            return super()._review_frame(obs,packet,snapshot,rgb,references)
        finally:
            self._prefer_whole_leaf=previous

    def _metric_frame(self,obs,frame,packet,frames):
        result=super()._metric_frame(obs,frame,packet,frames)
        if result is not None and self._prefer_whole_leaf:
            rows,pose,height=result
            admissible=[]
            for row in rows:
                l,t,r,b=row["native"]["bbox"]
                if min(r-l,b-t)>=36 and (r-l)*(b-t)>=.025*518**2 and min(l,t,518-r,518-b)>=3:
                    admissible.append(row)
            self._door_event(obs,"door_full_outline_gate",candidates=len(rows),admitted=len(admissible))
            return admissible,pose,height
        return result


class TrackedTurnDoorAgent(TrainedDoorAgent):
    keep_confirmed_turns=True


class TrackedMotionDoorAgent(TrackedTurnDoorAgent):
    keep_confirmed_translations=True


class ArchivedPromptDoorAgent(TrackedMotionDoorAgent):
    """Replay the initial mask decisions only when the observed images match."""
    def _review_init(self):
        super()._review_init()
        receipt,=(HERE/"trials/trained_execution").glob("*/accepted.json")
        run=json.loads(receipt.read_bytes())["run_id"]
        trace=ROOT/"mapping_runtime/runs"/run/"agent/vlm_calls.jsonl"
        self._archived_calls={r["context"]["step"]:r for r in map(json.loads,trace.read_bytes().splitlines())
                              if r["kind"]=="door_instance_split" and r["ok"] and r["context"]["step"]<=29}
        self._used_archive=set()

    def _inspect(self,obs,requested=None):
        step=int(obs.step_count)
        archived=self._archived_calls.get(step)
        if archived is None or step in self._used_archive:
            return super()._inspect(obs,requested=requested)
        expected={r["label"]:r["sha1"] for r in archived["images"]}
        original=self.vlm.chat_json

        def response(prompt,images=None,trace_kind="json",**kwargs):
            if trace_kind=="door_instance_split" and step not in self._used_archive:
                current={name:sha1(payload).hexdigest() for name,payload in images}
                keys=("sam_numbered_regions","earlier_door_view") if "earlier_door_view" in expected else (
                    "sam_numbered_regions","current_observation")
                if all(current.get(key)==expected[key] for key in keys):
                    self._used_archive.add(step)
                    self._door_event(obs,"door_archived_initial_reply")
                    return archived["parsed_output"]
            return original(prompt,images=images,trace_kind=trace_kind,**kwargs)

        with patch.object(self.vlm,"chat_json",side_effect=response):
            return super()._inspect(obs,requested=requested)


class ArrivalReviewDoorAgent(ArchivedPromptDoorAgent):
    require_arrival_review=True


if __name__=="__main__":
    ordinal,arm,output=sys.argv[1:]
    assert int(ordinal)==32
    branch.PANEL[32]=11,FINAL_STEP-11,"white_door_training_check"
    branch.PersistentRevisitAgent={"trained_doors":TrainedDoorAgent,"trained_execution":TrackedTurnDoorAgent,
                                   "trained_feedback":TrackedMotionDoorAgent,
                                   "tracked_control":ArchivedPromptDoorAgent,
                                   "verified_arrival":ArrivalReviewDoorAgent}[arm]
    branch.run(32,"new",Path(output))
