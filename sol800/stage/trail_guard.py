"""Let a pending exploration keep its route when a weak cue retraces the way in.

Only the unregistered visual-cue handoff calls this module. A pass-through
on an active exit, obstacle avoidance or a report is never filtered here.
"""
import numpy as np

# Same distance to the walked route as ExitMemory.options uses for unseen floor.
ROUTE_M = .78


def retrace(trail, moves):
    """Compare chronological positions to forward-step destinations in metres.

    One isolated crossing, a turn and travel in the original direction do
    not count. Both the old and proposed track must span the route tolerance.
    """
    past = np.asarray(trail, dtype=float)
    path = np.asarray(moves, dtype=float)
    if (past.ndim != 2 or path.ndim != 2 or min(len(past),len(path)) < 2
            or past.shape[1] != path.shape[1] or past.shape[1] not in (2,3)
            or not np.isfinite(past).all() or not np.isfinite(path).all()):
        return None
    span = None
    for i, point in enumerate(path):
        dist = np.linalg.norm(past - point, axis=1)
        j = int(dist.argmin())
        if dist[j] > ROUTE_M:
            span = None
            continue
        if span is None or j > span[1]:
            span = i, j
            continue
        start, old = span
        if j == old:
            continue
        walked = point - path[start]
        reverse = past[j] - past[old]
        if (np.linalg.norm(walked) > ROUTE_M and np.linalg.norm(reverse) > ROUTE_M
                and walked @ reverse > 0):
            return dict(first_move=start+1, last_move=i+1,
                        reverse_m=round(float(np.linalg.norm(reverse)), 3))
    return None


def preserve(agent, obs, hint, proposal):
    """Retain a live local exploration. Never consume the cue or move the agent."""
    leg = agent._xm.leg
    if not leg or not leg.get('local_extension') or not leg.get('path'):
        return False
    cut = int(getattr(agent, '_area_cut', -1))
    frames = getattr(agent, '_er_poses', {})
    n = int(obs.step_count)
    origin = frames.get(n)
    if origin is None or cut <= 0 or cut > n:
        return False
    from visual_approach import simulate
    path = proposal[0]
    trail = [frames[k][:3,3] for k in sorted(frames) if k < cut]
    moves = [[q[0],origin[1,3],-q[1]] for cmd,q in zip(path,simulate(agent._low_pose,path))
             if cmd == 1]
    evidence = retrace(trail,moves)
    if not evidence:
        return False
    agent._route_log(obs,'old_route_deferred',source_step=hint['stamp'],
                     area_start=cut,available_steps=len(leg['path']),
                     new_steps=len(path),**evidence)
    return True


def patch(source):
    """Add a check immediately before the exploratory handoff in a private copy."""
    hook = '            if data and np.linalg.norm(data[1]-v[\'point\'])>1.95:data=None'
    if source.count(hook) != 1 or 'from trail_guard import preserve' in source or 'from sight_guard import preserve' in source:
        raise ValueError('unexpected visual handoff interface')
    return source.replace(hook,hook+"""
            if data and getattr(self,'_guard_return_view',False):
                from trail_guard import preserve
                if preserve(self,obs,v,data):return""")
