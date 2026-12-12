"""Experimental resume of a started local floor approach after a new report.

Call install(agent) once and before(agent, obs) immediately before each act.
The receipt is the agent's committed claim and the observed report action.
There is no simulator feedback or access to target labels.
"""
import math
from copy import copy


def _scope(a, obs):
    return (obs.episode_id, id(a.instance_store), id(getattr(a, '_low_map', None)),
            getattr(a, '_area_tag', None), getattr(a, '_area_cut', None),
            getattr(a, '_area_entry', None), getattr(a, '_er_room', None))


def _emit(a, obs, event, **fields):
    name = 'floor_resume_' + event
    fields.update(source_step=a._fr_saved['born'], source_used=a._fr_saved['used'])
    a._floor_resume_events.append(dict(step=int(obs.step_count), event=name, **fields))
    a._route_log(obs, name, **fields)


def _save(a, obs, job):
    if not job or job.get('kind') != 'unvisited_floor' or job.get('_resumed'):
        return
    # A delayed native close must not re-register the old point in a new room.
    key = (id(job), job['born'])
    if not a._fr_watched or a._fr_watched[0] != key:
        a._fr_watched = key, _scope(a, obs)
    if (a._fr_watched[1] != _scope(a, obs) or not job['used'] or not job['path']
            or int(obs.step_count) <= job['born'] + job['used']):
        return
    if a._fr_saved and a._fr_saved['job_id'] == id(job):
        return
    a._fr_saved = dict(scope=_scope(a, obs), born=int(job['born']), used=int(job['used']),
                       job_id=id(job), point=copy(job['point']), stand=float(job['stand']),
                       receipt=None, archived=False)
    _emit(a, obs, 'saved', reason='interrupted')


def _expire(a, obs, why):
    _emit(a, obs, 'discarded', reason=why)
    a._fr_saved = None


def before(agent, obs):
    """Observe actual execution, without proposing or changing the action."""
    a, n = agent, int(obs.step_count)
    claims = len(a.instance_store.report_claims)
    committed = obs.previous_action == 6 and claims > a._fr_claims
    a._fr_claims = claims
    if a._fr_saved and _scope(a, obs) != a._fr_saved['scope']:
        _expire(a, obs, 'area_changed')
        return
    _save(a, obs, getattr(a, '_va_job', None))
    s = a._fr_saved
    if not s:
        return
    issued = s.pop('issued', None)
    if issued and n == issued[0] + 1:
        actual = obs.previous_action
        _emit(a, obs, 'executed' if actual == issued[1] else 'overridden',
              issued_step=issued[0], proposed=issued[1], actual=actual)
    if committed and s['receipt'] is None:
        s['receipt'] = n - 1
        _emit(a, obs, 'reported', report_step=n - 1)


def _new_work(a, n, receipt):
    """A failed older revision can yield only after native intent selection."""
    pending = a._inbox
    if pending and a._done_tick != n:
        return 'intent_not_checked'
    for iid, slot in pending.items():
        at = slot['at']
        if at > receipt:
            return 'new_revision'
        failure = getattr(a, '_instance_plan_failures', {}).get(iid)
        failed = isinstance(failure, dict) and failure.get('last_step', -1) >= at
        if not (slot['wait'] > n or slot['attempts'] > 0 or failed
                or iid in getattr(a, '_unreachable_instance_ids', ())):
            return 'untried_instance'
    for iid in getattr(a, '_cue_ready_instances', ()):
        if iid not in pending and not getattr(a.instance_store.get(iid), 'reported', False):
            return 'pending_cue'


def _route(a, obs, s):
    from visual_approach import connected_route
    return connected_route(a._low_map.cells, a._low_pose, s['point'],
                           a._obstacle_body_radius, int(obs.max_steps) - int(obs.step_count),
                           a._er_edges, s['stand'])


class _FloorResume:
    def _va_close(self, obs, why):
        job = getattr(self, '_va_job', None)
        if job and why == 'budget':
            _save(self, obs, job)
        s = self._fr_saved
        if s and job:
            if job.get('_resumed'):
                _emit(self, obs, 'end', reason=why, used=int(job['used']))
                self._fr_saved = None
            elif id(job) == s['job_id']:
                if why == 'budget':
                    s['archived'] = True
                    s['used'] = int(job['used'])
                    _emit(self, obs, 'archived', reason=why)
                else:
                    _expire(self, obs, why)
        return super()._va_close(obs, why)

    def _door_idle(self):
        job = getattr(self, '_va_job', None)
        if not self._fr_allowed or not (job and job.get('_resumed')):
            return super()._door_idle()
        return self._fr_idle()

    def _fr_idle(self):
        # Restrict the exception to the existing read-only idle predicate.
        # No planner, dispatcher or visual review sees a modified queue.
        inbox, ready = self._inbox, self._cue_ready_instances
        try:
            self._inbox, self._cue_ready_instances = {}, set()
            return super()._door_idle()
        finally:
            self._inbox, self._cue_ready_instances = inbox, ready

    def _fr_blocker(self, obs, s):
        n = int(obs.step_count)
        job = self._va_job
        if job and not job.get('_resumed') and (s['archived'] or id(job) != s['job_id']):
            return 'other_approach'
        if self._xm.leg or self._door_track or self._registered_leg():
            return 'active_leg'
        if self._last_motion_failed or self._nav_recovery_queue or self._motion_protected(obs):
            return 'motion_protected'
        if self._active_review or getattr(self, '_repeat_active', None):
            return 'active_review'
        if not self._area_landed or self._low_map.last_step != n:
            return 'await_current_map'
        reason = _new_work(self, n, s['receipt'])
        if reason:
            return reason
        if not self._fr_idle():
            return 'busy'

    def _fr_start(self, obs, s):
        n = int(obs.step_count)
        rem = int(obs.max_steps) - n
        if rem < 10 or math.dist(self._low_pose[:2], s['point']) <= .38:
            _expire(self, obs, 'short_budget_or_arrived')
            return False
        data = _route(self, obs, s)
        if not data or not data[0] or len(data[0]) > rem - 5 or math.dist(data[1], s['point']) > .68:
            _expire(self, obs, 'no_connected_route')
            return False
        path, goal, cost = data
        self._xm.at, self._xm.answer = -1, None
        self._xm_free_leg()
        self._room_state(obs).approach_goal = None
        self._va_at, self._va_answer = -1, None
        self._va_job = dict(kind='unvisited_floor', point=copy(s['point']), stand=s['stand'],
                            hint=None, start=copy(self._low_pose[:2]), goal=goal, path=path,
                            used=0, expected=None, tries=0, born=n,
                            deadline=n + min(rem - 1, len(path) + 15), align=0, _resumed=True)
        _emit(self, obs, 'replanned', report_step=s['receipt'], archived=s['archived'],
              actions=len(path), route_m=round(float(cost), 2), remaining=rem,
              pending_count=len(self._inbox))
        return True

    def _ae_drive(self, obs):
        s, n = self._fr_saved, int(obs.step_count)
        if not s or s['receipt'] is None:
            return super()._ae_drive(obs)
        if _scope(self, obs) != s['scope']:
            _expire(self, obs, 'area_changed')
            return super()._ae_drive(obs)
        why = self._fr_blocker(obs, s)
        if why:
            if s.get('blocked') != (n, why):
                _emit(self, obs, 'blocked', reason=why)
                s['blocked'] = (n, why)
            return super()._ae_drive(obs)
        if not (self._va_job or {}).get('_resumed') and not self._fr_start(obs, s):
            return super()._ae_drive(obs)
        self._fr_allowed = True
        try:
            return super()._ae_drive(obs)
        finally:
            self._fr_allowed = False

    def _va_step(self, obs):
        job = self._va_job
        if not (job and job.get('_resumed')):
            return super()._va_step(obs)
        if not self._fr_saved or self._fr_saved['scope'] != _scope(self, obs):
            return self._va_close(obs, 'area_changed')
        if not self._fr_allowed and int(obs.step_count) < job['deadline']:
            return None
        used = job['used']
        cmd = super()._va_step(obs)
        if cmd is not None and job['used'] > used:
            self._fr_saved['issued'] = int(obs.step_count), int(cmd)
            _emit(self, obs, 'proposed', action=int(cmd), used=int(job['used']))
        return cmd


def install(agent):
    if not isinstance(agent, _FloorResume):
        agent._fr_claims = len(agent.instance_store.report_claims)
        agent._fr_watched = None
        agent._fr_saved = None
        agent._fr_allowed = False
        agent._floor_resume_events = []
        agent.__class__ = type('FloorResumeAgent', (_FloorResume, type(agent)), {})
    return agent
