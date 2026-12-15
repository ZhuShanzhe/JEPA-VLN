"""Opt-in mixin for the native many-instance policy. No changes to scoring or stored claims."""
import json
import math
from pathlib import Path
import numpy as np

from coverage_route import SearchWindow,choose_route


class ContinueSearchMixin:
    def _search_state(self,obs):
        if getattr(self,"_continuation_id",None)!=obs.episode_id:
            self._continuation_id=obs.episode_id
            self._continuation_window=SearchWindow()
            self._continuation_last_attempt=-1
        return self._continuation_window

    def _search_needed(self,obs):
        if getattr(self,"_target_mode",None)!="many" or not getattr(self,"_target_count",None):
            return False
        if self._reported_count<self._target_count:return True
        provider=getattr(self,"continuation_quota",None)
        ledger=provider(obs) if provider is not None else None
        if not ledger:return False
        confirmed,pending=ledger.get("confirmed"),ledger.get("pending")
        if type(confirmed) is not int or type(pending) is not int:return False
        return 0<=confirmed<self._target_count and pending>0 and confirmed+pending<=self._reported_count

    def _continuation_note(self,obs,reason,**fields):
        out=Path(self.output_dir)/"continue_search.jsonl"
        with out.open("a") as log:
            log.write(json.dumps(dict(step=int(obs.step_count),reason=reason,**fields))+"\n")

    def _continuation_epoch(self,scale,grid):
        revision=getattr(self,"_frontier_server_revision",None)
        if not isinstance(revision,dict) or revision.get("num_loop_closures") is None:return None
        floor=getattr(grid,"floor_z",None)
        if floor is None or not math.isfinite(floor*scale):return None
        return int(revision["num_loop_closures"]),float(floor*scale),float(scale)

    def _live_epoch_matches(self,epoch):
        try:revision=self.client.get_state()
        except (OSError,TimeoutError,ConnectionError,RuntimeError):return False
        return isinstance(revision,dict) and revision.get("num_loop_closures")==epoch[0]

    def _window_admits(self,obs,state,new_route):
        step=int(obs.step_count)
        budget=min(300,int(obs.max_steps))
        if state.closed or step>=budget-1:return False
        if state.first is None:return True
        if step!=state.last_observed_step:
            state.last_observed_step=step
            if getattr(obs,"previous_action",None)==1 and not self._last_motion_failed:
                state.successful_forwards+=1
                if (getattr(self,"_last_feed_info",{}) or {}).get("is_keyframe"):
                    pose=self._estimated_current_pose()
                    if pose is not None:
                        place=np.asarray(pose[:2])*state.epoch[2]
                        if np.isfinite(place).all() and all(np.linalg.norm(place-other)>=.75 for other in state.keyframe_places):
                            state.keyframe_places.append(place)
        due=step>=state.window_start+state.max_steps or (new_route and len(state.visits)-state.window_offset>=state.max_routes)
        if not due:return True
        if self._last_frontier_step!=step:self._plan_exploration(obs,select=False)
        g=self._frontier_grid
        sc=self._metric_scale_value()
        if g is None or self._last_frontier_step!=step or not sc:return False
        epoch=self._continuation_epoch(sc,g)
        if (epoch is None or epoch[0]!=state.epoch[0] or not self._live_epoch_matches(epoch)
            or abs(epoch[1]-state.epoch[1])>.35 or abs(epoch[2]/state.epoch[2]-1.)>.1):return False
        area=float((g.free & g.semantic_inspected).sum()*(sc*g.res)**2)
        if not state.can_renew(area):
            state.closed=True
            self._continuation_note(obs,"no_new_coverage_before_window_limit")
            return False
        self._continuation_note(obs,"renewed_with_progress",forward=state.successful_forwards,
                                new_inspected_area_m2=round(area-state.base_area,3),separated_keyframe_places=len(state.keyframe_places))
        state.renew(step,area)
        return True

    def _try_continuation(self,obs,trigger):
        state=self._search_state(obs)
        step=int(obs.step_count)
        budget=min(300,int(obs.max_steps))
        if (self._continuation_last_attempt==step or not self._search_needed(obs)
            or not self._window_admits(obs,state,new_route=True)):
            return None
        self._continuation_last_attempt=step
        if self._last_frontier_step!=step:
            self._plan_exploration(obs,select=False)
        grid=self._frontier_grid
        scale=self._metric_scale_value()
        if (grid is None or self._last_frontier_step!=step or scale is None or not np.isfinite(scale)
                or scale<=0 or not np.isclose(scale*grid.unit_per_m,1.,rtol=.001)):
            self._continuation_note(obs,"stale_metric_grid",trigger=trigger)
            return None
        epoch=self._continuation_epoch(scale,grid)
        if epoch is None or not self._live_epoch_matches(epoch) or (state.epoch is not None and (epoch[0]!=state.epoch[0] or
            abs(epoch[1]-state.epoch[1])>.35 or abs(epoch[2]/state.epoch[2]-1.)>.1)):
            state.closed=True
            self._continuation_note(obs,"coordinate_frame_unavailable_or_changed",trigger=trigger)
            return None
        pose=self._estimated_current_pose()
        if pose is None:return None
        allowance=min(budget-step,(state.window_start if state.window_start is not None else step)+state.max_steps-step)
        chosen,reason=choose_route(grid,pose,scale,self._last_frontier_clusters,self._recent_frontiers,state.visits,
                                   allowance,step,self.frontier_cooldown_steps,self.frontier_cooldown_m)
        if chosen is None:
            self._continuation_note(obs,reason,trigger=trigger)
            return None
        chosen["key"]=self._frontier_key(chosen["world"],scale)
        if not self._activate_frontier(obs,chosen,source="bounded evidence continuation"):return None
        if state.first is None:state.base_area=float((grid.free & grid.semantic_inspected).sum()*(grid.res*scale)**2)
        state.add(np.asarray(chosen["world"])*scale,step,epoch)
        state.active_follower=self._explore_follower
        state.active_follower.x,state.active_follower.y,state.active_follower.yaw=map(float,pose)
        action=self._explore_follow(obs)
        self._continuation_note(obs,reason,trigger=trigger,route=len(state.visits),
                                path_cost_m=round(chosen["path_cost_m"],3),inspection_area_m2=round(chosen["inspection_area_m2"],3),
                                first_action=action)
        return action

    def _should_finish(self,obs):
        original=super()._should_finish(obs)
        if not original or not self._search_needed(obs):return original
        state=self._search_state(obs)
        if not self._window_admits(obs,state,new_route=False):return original
        if state.active_follower is not None and state.active_follower is self._explore_follower:
            if not self._live_epoch_matches(state.epoch):
                state.closed=True
                self._clear_current_target()
                self._continuation_note(obs,"active_map_epoch_changed")
                return original
            return False  # native act owns caption interruptions, collisions and the running follower
        act=self._try_continuation(obs,"native_many_finish")
        if act is None:return original
        self._finish_check_action=act
        return False

    def _execute_decider_result(self,observation,result,event,images=None):
        if (result.action=="FINISH" and self._search_needed(observation)):
            action=self._try_continuation(observation,"explicit_finish")
            if action is not None:return action
        if (result.action in ("GOTO_FRONTIER","EXPLORE") and self.mode=="explore"
            and self._search_needed(observation) and self._limited_frontier_supply()):
            action=self._try_continuation(observation,"no_novel_frontier")
            if action is not None:return action
        return super()._execute_decider_result(observation,result,event,images=images)

    def _limited_frontier_supply(self):
        candidates=self._last_frontier_clusters
        return not candidates or (len(candidates)==1 and (
            candidates[0].get("recently_attempted") or candidates[0].get("novelty")=="blocked"))

    def _explore_action(self,obs):
        state=self._search_state(obs)
        if state.active_follower is not None and self._explore_follower is state.active_follower:
            if not self._window_admits(obs,state,new_route=False):
                self._clear_current_target()
                state.active_follower=None
        # Invalid VLM selection eventually reaches this native fallback if no memory target exists.
        if (self.mode=="explore" and self._explore_follower is None and not self._scanning and not self._adjusting
            and not self._last_motion_failed and not self._explore_recovery_queue and not self._explore_recovery_stage
            and self._last_frontier_step==obs.step_count and not self._last_frontier_clusters and self._search_needed(obs)):
            action=self._try_continuation(obs,"empty_frontier_fallback")
            if action is not None:return action
        return super()._explore_action(obs)
