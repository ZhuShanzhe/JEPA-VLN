"""Offer observation history to the upper policy before repeating camera actions."""
from dataclasses import dataclass
from unittest.mock import patch

import cv2
import numpy as np

from view_coverage import offsets

CAMERA_REQUESTS = {"SCAN", "TURN_LEFT", "TURN_RIGHT", "LOOK_UP", "LOOK_DOWN"}
YAW_DELTA = {"TURN_LEFT":30., "TURN_RIGHT":-30.}
PITCH_DELTA = {"LOOK_UP":30., "LOOK_DOWN":-30.}
SAME_STATION_M = .12


@dataclass
class SavedView:
    step: int
    position: np.ndarray
    yaw: float
    pitch: float
    hfov: float
    jpeg: bytes
    depth_fraction: float


class ObservationHistory:
    def __init__(self):
        self.views = []
        self.last_step = None

    def remember(self, step, station, rgb, depth):
        if self.last_step == step:
            return
        self.last_step = step
        position,yaw,pitch,hfov = station
        sample = np.asarray(depth)[::8,::8]
        valid = float(np.mean(np.isfinite(sample) & (sample>.10) & (sample<9.95)))
        if valid < .45:
            return
        image=np.asarray(rgb)
        ok,jpeg=cv2.imencode(".jpg",cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,84])
        if not ok:
            return
        data=jpeg.tobytes()
        if any(row.jpeg==data and np.linalg.norm(row.position-position)<=SAME_STATION_M
               for row in self.views[-15:]):
            return
        self.views.append(SavedView(step,np.asarray(position).copy(),yaw,pitch,hfov,data,valid))
        self.views=self.views[-360:]

    def relevant(self, action, station):
        if action not in CAMERA_REQUESTS or station is None:
            return [],0.
        pos,yaw,pitch,hfov=station
        desired_pitch=pitch+PITCH_DELTA.get(action,0.)
        desired_yaw=yaw+YAW_DELTA.get(action,0.)
        aim=(np.ones(24,dtype=bool) if action=="SCAN" else
             abs(offsets(desired_yaw))<=hfov*.40)
        candidates=[]
        for row in reversed(self.views):
            distance=float(np.linalg.norm(pos-row.position))
            if distance>SAME_STATION_M or abs(row.pitch-desired_pitch)>8.:
                continue
            footprint=(abs(offsets(row.yaw))<=min(hfov,row.hfov)*.40) & aim
            if footprint.any():
                candidates.append((row,footprint,distance))
        picked=[]
        covered=np.zeros(24,dtype=bool)
        limit=6 if action=="SCAN" else 2
        for _ in range(limit):
            ranked=[(int(np.count_nonzero(mask & ~covered)),-dist,row.step,index)
                    for index,(row,mask,dist) in enumerate(candidates)]
            if not ranked or max(ranked)[0]==0:
                break
            row,mask,_=candidates.pop(max(ranked)[-1])
            covered|=mask
            picked.append(row)
        fraction=float(np.count_nonzero(covered)/max(1,aim.sum()))
        minimum=.88 if action=="SCAN" else .84
        return (picked,fraction) if fraction>=minimum else ([],fraction)


def review_request(vlm, obs, action, reason, history, fraction):
    """A negative answer must be explicit. Keep the original action on ambiguity."""
    if vlm is None or not vlm.enabled:
        return None
    vlm.set_trace_context(episode=str(obs.episode_id),step=int(obs.step_count),
                          event="stored_observation_review")
    images=[("current_camera",vlm.encode_rgb(obs.rgb))]
    metadata=[]
    for row in history:
        images.append((f"saved_view_step_{row.step}",row.jpeg))
        metadata.append(dict(step=row.step,yaw=row.yaw,pitch=row.pitch,
                             valid_depth_fraction=round(row.depth_fraction,2)))
    prompt=(
        f"The navigation policy requested camera action {action}. Its stated purpose: {reason or 'unspecified'}. "
        f"History covers {fraction:.0%} of the requested angular view from approximately this same position. "
        f"Historical RGB images and valid depth fractions: {metadata}. "
        "Decide if physically executing this exact request now is still necessary. "
        "If the stored material already answers an information-only request, use it and decline the repeat. "
        "Approve if completing a route, obtaining fresher aligned geometry, checking a possible change, "
        "or seeing an occluded or uncertain instance genuinely needs this new observation. "
        "Matching an old angle alone does not invalidate a navigation or safety action. "
        'Return JSON with boolean execute and a short reason explaining what is still missing, if anything.')
    reply=vlm.chat_json(prompt,images,trace_kind="stored_observation_review")
    if isinstance(reply,dict) and type(reply.get("execute")) is bool:
        return dict(execute=reply["execute"],reason=str(reply.get("reason",""))[:280])
    return None


def survey_turn(position,yaw,pitch,hfov,coverage,native_choice):
    """Prefer an immediately unseen view. Permit transit toward a distinct gap."""
    seen=coverage.covered(position,pitch)
    gain=lambda n: int(np.count_nonzero(~seen & (abs(offsets(yaw+30*n))<=.40*hfov)))
    left,right=gain(1),gain(-1)
    if left or right:
        if left==right:
            return native_choice
        return 2 if left>right else 3
    return native_choice


class HistoryObservationReview:
    def _saved_observations(self,obs):
        if getattr(self,"_history_episode",None)!=obs.episode_id:
            self._history_episode=obs.episode_id
            self._observation_history=ObservationHistory()
            self._history_review_cache={}
        return self._observation_history

    def _feed_frame(self,obs):
        result=super()._feed_frame(obs)
        room=self._room_state(obs)
        depth=getattr(self,"_obstacle_depth",None)
        if room.station is not None and depth is not None:
            self._saved_observations(obs).remember(int(obs.step_count),room.station,obs.rgb,depth)
        return result

    def _execute_decider_result(self, obs, result, event, images=None):
        import room_exit_survey
        room=self._room_state(obs)
        action=result.action
        if action not in CAMERA_REQUESTS:
            return super()._execute_decider_result(obs,result,event,images)
        history,fraction=self._saved_observations(obs).relevant(action,room.station)
        if not history:
            old_would_skip=room_exit_survey.requested_view_already_covered(
                action,getattr(result,"reason",""),room.station,room.coverage)
            with patch.object(room_exit_survey,"requested_view_already_covered",return_value=False):
                executed=super()._execute_decider_result(obs,result,event,images)
            if action=="SCAN" and old_would_skip:
                room.native_purpose_scan=True
            return executed
        reason=str(getattr(result,"reason","") or "")
        if getattr(self,"_reusing_camera_scan",False):
            self._route_log(obs,"stored_observation_scan_loop_avoided",requested=action)
            return self._autonomous_explore_action(obs)
        key=(int(obs.step_count),action,reason)
        if key not in self._history_review_cache:
            self._history_review_cache[key]=review_request(self.vlm,obs,action,reason,history,fraction)
        verdict=self._history_review_cache[key]
        self._route_log(obs,"stored_observation_review",requested=action,purpose=reason,
                        frames=[row.step for row in history],angular_coverage=fraction,verdict=verdict)
        if verdict is not None and not verdict["execute"]:
            self._stamp_pending_outcome("reused:historical_observation",verdict["reason"])
            if event=="adjustment" and getattr(self,"_adjusting",False):
                self._adjustment_reused_history=(int(obs.step_count),history)
                return None
            if action=="SCAN":
                self._scan_images=[row.jpeg for row in history]
                self._scanning=False
                self._reusing_camera_scan=True
                try:
                    return self._scan_complete_decision(obs)
                finally:
                    self._reusing_camera_scan=False
            return self._autonomous_explore_action(obs)
        # The upper policy's approval takes precedence over the older generic
        # coverage-only rejection. A confirmed panoramic request must really scan.
        with patch.object(room_exit_survey,"requested_view_already_covered",return_value=False):
            executed=super()._execute_decider_result(obs,result,event,images)
        if action=="SCAN":
            room.native_purpose_scan=True
        return executed

    def _end_adjustment_and_resume(self,obs,reason):
        saved=getattr(self,"_adjustment_reused_history",None)
        if reason=="invalid" and saved is not None and saved[0]==int(obs.step_count):
            self._adjustment_reused_history=None
            self._adjust_context_images=[
                *self._adjust_context_images,
                *((f"saved_view_step_{row.step}",row.jpeg) for row in saved[1]),
            ]
            reason="historical_observation"
            if self._adjust_pitch_steps:
                self._adjust_leveling=True
                self._adjust_end_reason=reason
                return self._level_adjustment_camera(obs)
        return super()._end_adjustment_and_resume(obs,reason)

    def _yield_to_exploration(self,obs):
        action=super()._yield_to_exploration(obs)
        room=self._room_state(obs)
        if action in (1,2,3) and room.active is not None and room.station is not None:
            room.history_survey_suspended=(room.station[0].copy(),int(obs.step_count)+2)
            room.active=None
            self._route_log(obs,"survey_yielded_to_active_exploration",action=int(action))
        return action

    def _survey_action(self,obs):
        room=self._room_state(obs)
        if room.station is None:
            return super()._survey_action(obs)
        position,yaw,pitch,hfov=room.station
        suspended=getattr(room,"history_survey_suspended",None)
        native=room.coverage.next_turn
        upcoming=survey_turn(*room.station,room.coverage,native(*room.station))
        if suspended is not None:
            origin,expire=suspended
            if int(obs.step_count)<=expire and np.linalg.norm(position-origin)<=.30:
                seen=room.coverage.covered(position,pitch)
                delta=30. if upcoming==2 else -30.
                immediate=upcoming is not None and np.any(
                    ~seen & (abs(offsets(yaw+delta))<=.40*hfov))
                if not immediate:
                    self._route_log(obs,"survey_return_deferred",requested=upcoming)
                    return None
            else:
                room.history_survey_suspended=None

        def prefer_new_bearing(*station):
            return upcoming

        with patch.object(room.coverage,"next_turn",prefer_new_bearing):
            return super()._survey_action(obs)


def install_history_observation_review(agent):
    agent.__class__=type("HistoryObservationReviewAgent",(HistoryObservationReview,type(agent)),{})


