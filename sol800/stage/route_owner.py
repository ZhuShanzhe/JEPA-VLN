"""Synchronize a local movement only with its continuing route owner."""
from hashlib import sha256
import inspect
from pathlib import Path

KNOWN_ROUTE = '4b4088a6795f28155a13cea2e3a9145f0a7c0bdea68f15130f48e11724fac201'


def tick(agent, obs, fallback):
    agent._route_state(obs)
    owner = agent._explore_follower
    if owner is None or agent._explore_recovery_stage:
        return fallback(obs)
    action = agent._route_action(obs, 'explore')
    if action is None:
        if agent._route_return:
            agent._route_return=False
            return agent._choose_high_level_target(obs,'world_state_updated')
        return fallback(obs)
    current = agent._explore_follower
    if owner is not current:
        agent._route_log(obs,'route_owner_released', action=int(action),
                         replacement=current is not None)
    elif action in (1,2,3,4,5):
        primary = getattr(agent, 'follower', None)
        primary_pose = primary is not None and primary.anchor_frame >= 0
        applied_by_native = ((primary_pose and primary is owner) or
                        (not primary_pose and agent._adjusting and owner.anchor_frame >= 0))
        if not applied_by_native:
            owner.dead_reckon(action)
    return action


def install(agent):
    route, = (c for c in type(agent).__mro__ if c.__name__=='NativeRouteAgent')
    if route.__dict__.get('_guard_owner_installed',False):
        return
    source=Path(inspect.getsourcefile(route))
    if sha256(source.read_bytes()).hexdigest()!=KNOWN_ROUTE:
        raise RuntimeError("Unverified route owner contract")
    def follow(self, observation):
        return tick(self, observation, super(route,self)._explore_follow)
    route._explore_follow=follow
    route._guard_owner_installed=True
