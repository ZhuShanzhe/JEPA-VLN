"""Only expand an ongoing exploration request while the original report count is below quota."""
from pathlib import Path
import sys

from agents.nav_agent import NavAgent
from continue_agent import ContinueSearchMixin

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "most_resume_align_20261130"))
from align_agent import AlignedRevisitAgent


class SubquotaExploreMixin(ContinueSearchMixin):
    # Both the original counting condition and the whole-image/all-goals modes run native code.
    _should_finish = NavAgent._should_finish

    def _search_needed(self, obs):
        target = getattr(self, "_target_count", None)
        return (getattr(self, "_target_mode", None) == "many" and
                target is not None and 0 <= self._reported_count < int(target))

    def _execute_decider_result(self, observation, result, event, images=None):
        # Only existing exploratory choices can receive a coverage route. The native
        # dispatcher owns FINISH, REPORT_FOUND, GOTO_INSTANCE, SCAN and all other requests.
        if result.action in ("GOTO_FRONTIER", "EXPLORE") and self._search_needed(observation):
            return super()._execute_decider_result(observation, result, event, images=images)
        return NavAgent._execute_decider_result(self, observation, result, event, images=images)

    def _explore_action(self, obs):
        if self._search_needed(obs):
            return super()._explore_action(obs)
        return NavAgent._explore_action(self, obs)


class NativeContinuedSearchAgent(SubquotaExploreMixin, NavAgent):
    """Native MOST-Nav and an optional fallback for ongoing subquota exploration."""


class ContinuedSearchAgent(SubquotaExploreMixin, AlignedRevisitAgent):
    """Same native report path, with the existing local waypoint execution."""
