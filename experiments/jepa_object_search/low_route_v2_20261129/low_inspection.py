"""Check each translation against persistent low-level observations and charge every camera action."""
from collections import Counter, deque
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT/d) for d in ("low_memory_20261129", "layout_audit_20261129",
                                      "layout_map_bridge_20261129","reactive_view_20261129")]
from low_memory import LowMap
from layout_memory import OccupancyPatch, DX, DZ

FORWARD, LEFT, RIGHT, LOOK_DOWN, LEVEL = range(1,6)
PITCH_DEG = -65.
MODES = ("cached_pitch", "no_cache_pitch", "level_only", "passive","cost_aware")


def pose(frame):
    return tuple(float(frame[k]) for k in ("x","z","yaw"))


def source_generation(memory):
    return getattr(memory,"world",memory)


def route_patch(frame, memory, forbidden, serial, allow_cache=True):
    x,z,_ = pose(frame)
    episode, floor = frame.get("episode","local-inspection"), frame.get("floor",0)
    stamp = frame.get("frame_id",serial)
    p = OccupancyPatch(x,z,episode,floor,stamp)
    xx,zz = p.cx+DX,p.cz+DZ
    prior = frame.get("layout_patch")
    if prior is not None and prior.scope==p.scope and prior.frame_id==stamp:
        p.cells[:] = prior.query(xx,zz)
    if allow_cache:
        # A map that was previously clear can still have a newly observed low obstacle.
        low = memory.query(xx,zz)==2
        # Inflate sparse 10cm hits for the 17cm-radius body, since planner queries centre lines.
        padded=np.pad(low,1)
        solid=np.logical_or.reduce([padded[a:a+len(xx),b:b+len(xx)] for a in range(3) for b in range(3)])
        p.cells[solid]=2
    for (fx,fz),reason in list(forbidden.items()):
        if reason is not None:
            backing, swept = reason
            if backing is not source_generation(memory) or memory.sweep(*swept)["state"]=="clear":
                del forbidden[fx,fz]
                continue
        p.cells[(xx-fx)**2+(zz-fz)**2 < .145**2]=2
    return p


class LowInspection:
    def __init__(self, base, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.initial,self.encoder,self.reroute,self.verifier=base.initial,base.encoder,base.reroute,base.verifier
        self.mode=mode

    def run(self, source, source_box, forward_steps, budget, move, directory):
        from inspection_session import save_confirmation
        if forward_steps not in (4,8,12) or budget<0 or not np.allclose(pose(source),0,atol=1e-4):
            raise ValueError("invalid local initial pose or action budget")
        if abs(float(source.get("pitch_deg",0)))>1e-4:
            raise ValueError("source must start level")
        verifier=self.verifier(source["rgb"],source["depth"],source_box)
        history=[]
        mem=LowMap()
        stats=Counter()
        plan=deque((LEFT,RIGHT))
        first=True
        from_grid=False
        context=None
        t=0
        current=source
        forbidden={}
        previous_external=False
        previous_scope=None
        yaw_trials=set()
        last_yaw_probe=False
        # The blind control receives the same camera and information on its current inspection.
        # It drops positive clearance evidence between translations. Known obstacles still veto.
        force_fresh=self.mode=="no_cache_pitch"

        def record(frame, down):
            nonlocal mem,previous_external,previous_scope
            external=frame.get("low_map")
            scope=(frame.get("episode"),frame.get("floor"),frame.get("map_epoch"))
            if external is None:
                if previous_external or scope!=previous_scope:
                    mem=LowMap()
                mem.observe(frame["depth"],pose(frame),step=t,pitch_deg=PITCH_DEG if down else 0.)
            previous_external=external is not None
            previous_scope=scope
            return external if external is not None else mem

        def act(a):
            nonlocal t,current
            if t>=budget:
                raise RuntimeError("primitive would exceed budget")
            prev=current
            current=dict(move(int(a)))
            t+=1
            expected=PITCH_DEG if a==LOOK_DOWN else 0.
            if (a in (LOOK_DOWN,LEVEL) and "pitch_deg" not in current) or abs(float(current.get("pitch_deg",0))-expected)>.5:
                raise ValueError("actuator did not supply the requested calibrated pitch")
            if a in (LOOK_DOWN,LEVEL) and not np.allclose(pose(prev),pose(current),atol=1e-4):
                raise ValueError("inspection tilt moved the robot base")
            if a==FORWARD:
                displacement=np.linalg.norm(np.asarray(pose(current)[:2])-pose(prev)[:2])
                current["bump"]=bool(current.get("bump",False) or displacement<.23)
                stats["forward_attempts"]+=1
                stats["forward_stalls"]+=int(current["bump"])
            return record(current,a==LOOK_DOWN)

        def done(status,**rest):
            return dict(status=status,actions_used=t,low_counts=dict(stats),**rest)

        def invalidate(frame,physical=False):
            # A queued first segment or committed suffix may have just been invalidated.
            plan.clear()
            if hasattr(self.reroute,"suffix"):
                self.reroute.suffix=()
                self.reroute.goal=None
            x,z,yaw=pose(frame)
            cell=(round(x-.25*math.sin(yaw),3),round(z+.25*math.cos(yaw),3))
            if physical or cell not in forbidden or forbidden[cell] is not None:
                forbidden[cell]=None if physical else (source_generation(memory),(x,z,yaw))

        memory=record(source,False)
        while True:
            # Tilted frames never enter the horizontal image/odometry policy or the reporting head.
            history.append(current)
            accepted=verifier.observe(current["rgb"],current["depth"],pose(current))
            if accepted["accept"]:
                path=save_confirmation(directory,current,accepted,t)
                return done("confirmed",evidence_directory=str(path))
            if t>=budget:
                return done("budget_exhausted")
            if current.get("bump",False):
                invalidate(current,physical=True)
            retries=0
            while True:
                if not plan:
                    if first:
                        from prior_cues_score import visual_input
                        l,u,r,b=map(int,source_box)
                        rgb=source["rgb"][...,:3]
                        context=self.encoder.encode([visual_input(rgb),visual_input(rgb[u:b,l:r])]).ravel()
                        initial=self.initial.choose(context,source_box,source["depth"],history[1]["depth"],forward_steps,budget-t)
                        plan.extend(initial["actions"]);first=False
                    if not plan:
                        patch=route_patch(current,memory,forbidden,len(history)-1)
                        next_route=self.reroute.choose(context,source_box,source["depth"],history,budget-t,external=patch)
                        plan.extend(next_route["actions"])
                        from_grid=True
                    if not plan:
                        return done("no_supported_view")
                    if len(plan)>budget-t:
                        raise ValueError("planned motions exceed remaining budget")
                a=int(plan[0])
                if a not in (FORWARD,LEFT,RIGHT):
                    raise ValueError("unexpected navigation action")
                if a!=FORWARD:
                    plan.popleft();memory=act(a);break
                x,z,h=pose(current)
                ev=memory.sweep(x,z,h);key=ev["key"]
                state=ev["state"]
                if self.mode=="cost_aware" and state=="unknown":
                    from equivalent_route import equivalent
                    original=tuple(plan)+(tuple(self.reroute.suffix) if from_grid else ())
                    patch=route_patch(current,memory,forbidden,len(history)-1)
                    replacement=equivalent(history,original,budget-t,patch,memory,self.reroute.previous.checker)
                    stats["known_detour_queries"]+=1
                    if replacement is not None:
                        stats["known_detours_selected"]+=1
                        stats["known_detour_extra_actions"]+=len(replacement)-len(original)
                        self.reroute.suffix=()
                        plan=deque(replacement)
                        continue
                if state=="clear" and not force_fresh:
                    stats["cached_clear_forwards"]+=1
                if state=="blocked":
                    stats["known_obstacle_vetoes"]+=1
                elif self.mode in ("cached_pitch","no_cache_pitch","cost_aware") and (force_fresh or state=="unknown"):
                    if not force_fresh and memory.attempted(key):
                        stats["previous_inconclusive_probe_skipped"]+=1
                    elif budget-t>=3:
                        # Reserve enough for a down/up pair and at least one subsequent navigation step.
                        previously_known=state=="clear"
                        before_probe=source_generation(memory)
                        memory.mark_attempt(key)
                        stats["new_probe_pairs"]+=1
                        stats["probes_on_known_clear"]+=int(previously_known)
                        tilted=act(LOOK_DOWN)
                        fresh=LowMap() if force_fresh else tilted
                        if force_fresh:
                            fresh.observe(current["depth"],pose(current),pitch_deg=PITCH_DEG)
                        state=fresh.sweep(x,z,h)["state"]
                        memory=act(LEVEL)
                        history[-1]=current
                        stats["probe_"+state]+=1
                        # A new external map epoch may have invalidated the previously proposed step.
                        restored=memory.sweep(x,z,h)
                        if (before_probe is not source_generation(tilted) or before_probe is not source_generation(memory)
                                or restored["key"]!=key):
                            stats["map_changed_during_scan"]+=1
                            return done("map_changed_replan_required")
                        if restored["state"]=="blocked":state="blocked"
                        elif state=="clear" and restored["state"]!="clear":state="unknown"
                        if state=="clear":
                            state="probed_clear"
                    else:
                        stats["insufficient_probe_budget"]+=1
                elif self.mode=="passive" and state=="unknown":
                    # This diagnostic retains the preceding grid's admissibility in unseen cells.
                    state="grid_fallback"
                if state in ("clear","probed_clear","grid_fallback") and not (force_fresh and state=="clear"):
                    if memory.attempted(key) and state=="clear":
                        stats["previously_inspected_clear_forwards"]+=1
                    plan.popleft()
                    memory=act(FORWARD);break
                # Old protocol cannot look below the horizontal field of view. One new yaw
                # can expose an alternative route, but never labels the unobserved landing free.
                invalidate(current)
                retries+=1
                if self.mode=="level_only" and state=="unknown" and key not in yaw_trials and not last_yaw_probe:
                    yaw_trials.add(key);last_yaw_probe=True
                    stats["level_surveys"]+=1
                    memory=act(LEFT);break
                if retries>=2 or t>=budget:
                    return done("no_supported_view")
            if a==FORWARD and state in ("clear","probed_clear","grid_fallback"):
                last_yaw_probe=False


def load_low_inspection(mode="cached_pitch",device="cpu"):
    from inspection import load_layout_inspection
    return LowInspection(load_layout_inspection(device),mode)
