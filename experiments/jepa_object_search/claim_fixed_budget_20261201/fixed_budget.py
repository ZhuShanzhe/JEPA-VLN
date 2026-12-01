"""Two matched fixed-horizon policies for the five frozen count-based tasks."""
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'claim_control_20261130e'))
from controlled_agent import MatchedTurnAgent, SharedClaimAgent
from agents import planner


class FixedBudgetMixin:
    """The native evaluator owns truncation after actions 0 through 299."""

    def _fixed_active(self, obs):
        return (str(getattr(obs, 'target_mode', '')).lower() == 'many'
                and 0 <= int(obs.step_count) < min(300, int(obs.max_steps)))

    def _at_nominal_quota(self):
        quota = self._target_count
        return quota is not None and int(quota) > 0 and self._reported_count >= int(quota)

    def _fixed_note(self, obs, event, **extra):
        if getattr(self, 'output_dir', None):
            row = dict(step=int(obs.step_count), event=event,
                       reported=int(self._reported_count), quota=int(self._target_count), **extra)
            with (Path(self.output_dir)/'fixed_budget.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')

    def _should_finish(self, obs):
        original = super()._should_finish(obs)
        if not original or not self._fixed_active(obs):
            return original
        # On 'reported', act() will clear the old target and ask the native planner.
        self._fixed_note(obs, 'native_quota_finish_suppressed')
        return False

    def _search_needed(self, obs):
        if self._fixed_active(obs) and self._at_nominal_quota():
            return True
        return super()._search_needed(obs)

    def _ordered_memory_nodes(self):
        obs = getattr(self, '_last_observation', None)
        if obs is None or not self._fixed_active(obs) or not self._at_nominal_quota():
            return super()._ordered_memory_nodes()
        # Native 'many' passes need=0 after quota. Reuse its 'all' planner with
        # the same locations, distances and available (unreported) nodes.
        instances = self.instance_store.available()
        if not instances:
            return []
        start = self._current_aligned_xy()
        if start is None:
            return instances
        ordered, _ = planner.plan_multi(start, instances, math.dist, need=len(instances))
        return ordered

    def _build_decider_input(self, observation, local_map=False):
        state, view = super()._build_decider_input(observation, local_map=local_map)
        if not self._fixed_active(observation) or not self._at_nominal_quota():
            return state, view
        # Original request and its full appearance/landmark constraints remain in
        # task.goal. The evaluator receives its original mode and original quota.
        task = dict(state['task'], mode='all', expected=None,
                    original_requested_count=int(self._target_count),
                    fixed_budget_instruction=(
                        'The original requested report count has been reached in your own ledger. '
                        'Continue finding additional distinct instances matching exactly the same '
                        'object description, appearance and landmark constraints in task.goal. '
                        'Report each separately when justified. The remaining action budget ends the search.'))
        return dict(state, task=task), view

    def _execute_decider_result(self, observation, result, event, images=None):
        if result.action=='FINISH' and self._fixed_active(observation):
            # This calls the real frontier planner/follower, then its existing
            # collision-aware basic exploration only if no reachable frontier exists.
            # Never invoke a second VLM from the STOP handler.
            action=self._autonomous_explore_action(observation)
            if action not in (1,2,3):
                raise RuntimeError('native autonomous exploration did not return a movement')
            self._fixed_note(observation, 'explicit_finish_replaced', replacement_action=int(action))
            return action
        return super()._execute_decider_result(observation, result, event, images=images)


class FixedBudgetTurnAgent(FixedBudgetMixin, MatchedTurnAgent):
    pass


class FixedBudgetJepaAgent(FixedBudgetMixin, SharedClaimAgent):
    pass
