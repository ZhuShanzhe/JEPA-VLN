"""Local inspection with joint position and heading proposals after obstruction."""
from collections import Counter, deque
from pathlib import Path
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"low_route_v2_20261129"))
from low_inspection import (LowInspection, LowMap, PITCH_DEG, FORWARD, LEFT, RIGHT,
                            LOOK_DOWN, LEVEL, pose, route_patch, source_generation)


class BlockedInspection(LowInspection):
    def __init__(self, base, ranker=None):
        super().__init__(base, "cached_pitch")
        self.ranker = ranker

    def run(self, source, source_box, forward_steps, budget, move, directory):
        from inspection_session import save_confirmation
        from equivalent_route import endpoint
        from joint_waypoint import choose
        from grid_policy import prefix
        from observation_actor import assess_plans
        from prior_cues_score import visual_input
        if forward_steps not in (4,8,12) or budget<0 or not np.allclose(pose(source),0,atol=1e-4):
            raise ValueError("invalid local initial pose or action budget")
        if abs(float(source.get("pitch_deg",0)))>1e-4:
            raise ValueError("source must start level")
        verifier = self.verifier(source["rgb"],source["depth"],source_box)
        # The source packet may carry contact from the upstream exploration action. This
        # request has not issued a motion yet; the upstream map supplies any contact evidence.
        current, history, plan = dict(source,bump=False), [], deque((LEFT,RIGHT))
        t, first = 0,True
        stats, forbidden = Counter(),{}
        mem, previous_external, previous_scope = LowMap(), False,None
        recovery, excluded, target = False, [],None
        planned_goal = target_family = None
        context = None
        forwards_since_check = 0

        def record(frame,down):
            nonlocal mem, previous_external, previous_scope
            external = frame.get("low_map")
            scope = (frame.get("episode"),frame.get("floor"),frame.get("map_epoch"))
            if external is None:
                if previous_external or scope != previous_scope:
                    mem = LowMap()
                mem.observe(frame["depth"],pose(frame),step=t,pitch_deg=PITCH_DEG if down else 0.)
            previous_scope,previous_external = scope,external is not None
            return external if external is not None else mem

        def act(action):
            nonlocal t,current
            if t>=budget: raise RuntimeError("primitive would exceed budget")
            prev = current
            current = dict(move(int(action)))
            t += 1
            expected = PITCH_DEG if action==LOOK_DOWN else 0.
            if (action in (LOOK_DOWN,LEVEL) and "pitch_deg" not in current) or abs(float(current.get("pitch_deg",0))-expected)>.5:
                raise ValueError("invalid camera pitch")
            if action in (LOOK_DOWN,LEVEL) and not np.allclose(pose(prev),pose(current),atol=1e-4):
                raise ValueError("inspection tilt moved the robot base")
            if action==FORWARD:
                ds = np.linalg.norm(np.array(pose(current)[:2])-pose(prev)[:2])
                current["bump"] = bool(current.get("bump", False) or ds<.23)
                stats["forward_attempts"] += 1
                stats["forward_stalls"] += int(current["bump"])
                stats["recovery_forwards"] += int(recovery)
            return record(current,action==LOOK_DOWN)

        def done(status, **rest):
            return dict(status=status,actions_used=t,low_counts=dict(stats),**rest)

        def reject(blocked,physical=False):
            nonlocal target,recovery,planned_goal,forwards_since_check,target_family
            if blocked:
                if not recovery:
                    stats["first_recovery_step"] = t
                recovery = True
                stats["recovery_triggers"] += 1
            if recovery and planned_goal is not None:
                excluded.append((np.array(planned_goal),None if target is None else target[1]))
            target = planned_goal = target_family = None
            plan.clear()
            forwards_since_check = 0
            self.reroute.suffix = ()
            self.reroute.goal = None
            x,z,h = pose(current)
            cell = (round(x-.25*math.sin(h),3),round(z+.25*math.cos(h),3))
            if physical or cell not in forbidden or forbidden[cell] is not None:
                forbidden[cell] = None if physical else (source_generation(memory),(x,z,h))

        memory = record(current,False)
        while True:
            history.append(current)
            if target is not None and not plan:
                x,z,h = pose(current)
                end, direction = target
                aligned = math.cos(h-direction)>math.cos(math.radians(10))
                arrived = np.linalg.norm(np.array((x,z))-end)<=.14 and aligned
                stats["recovery_reached"] += int(arrived)
                stats[f"joint_{target_family}_reached"] += int(arrived)
                stats["recovery_missed_endpoint"] += int(not arrived)
                excluded.append((end.copy(),direction))
                target = planned_goal = target_family = None
            result = verifier.observe(current["rgb"],current["depth"],pose(current))
            if result["accept"]:
                evidence = save_confirmation(directory,current,result,t)
                return done("confirmed",evidence_directory=str(evidence))
            if t>=budget: return done("budget_exhausted")
            if current.get("bump",False):
                reject(True,physical=True)
            retries = 0
            while True:
                if not plan:
                    if first:
                        l,u,r,b = map(int,source_box)
                        rgb = source["rgb"][...,:3]
                        context = self.encoder.encode([visual_input(rgb),visual_input(rgb[u:b,l:r])]).ravel()
                        old = self.initial.choose(context,source_box,source["depth"],history[1]["depth"],forward_steps,budget-t)
                        plan.extend(old["actions"])
                        first = False
                        planned_goal = endpoint(*pose(current),plan)[:2] if plan else None
                    if not plan and recovery:
                        decision = choose(self.reroute,context,source_box,source["depth"],history,budget-t,
                                          memory,forbidden,excluded,self.ranker)
                        kind = decision["kind"]
                        stats["recovery_attempted"] += 1
                        stats["recovery_candidates"] += decision.get("candidates",0)
                        if kind=="waypoint":
                            stats["recovery_waypoints"] += 1
                            target_family = decision["family"]
                            stats[f"joint_{target_family}_selected"] += 1
                            stats["joint_off_axis_selected"] += int(decision["offset"]!=0)
                            target = decision["goal"],decision["yaw"]
                            planned_goal = target[0]
                            forwards_since_check = 0
                        else:
                            stats["recovery_surveys" if kind=="survey" else "recovery_no_route"] += 1
                        plan.extend(decision["actions"])
                    elif not plan:
                        patch = route_patch(current,memory,forbidden,len(history)-1)
                        decision = self.reroute.choose(context,source_box,source["depth"],history,budget-t,external=patch)
                        plan.extend(decision["actions"])
                        full = tuple(plan)+tuple(self.reroute.suffix)
                        planned_goal = endpoint(*pose(current),full)[:2] if full else None
                    if not plan: return done("no_supported_view")
                    if len(plan)>budget-t: raise ValueError("proposed route exceeds budget")
                a = plan[0]
                if a not in (FORWARD,LEFT,RIGHT): raise ValueError("unexpected action")
                if a!=FORWARD:
                    plan.popleft()
                    memory = act(a)
                    break
                if target is not None and forwards_since_check>=2:
                    remaining_prefix = prefix(tuple(plan))
                    ok,_ = assess_plans([remaining_prefix],current["depth"],self.reroute.previous.checker)
                    if not ok[0]:
                        stats["recovery_prefix_rejected"] += 1
                        excluded.append(target)
                        target = planned_goal = target_family = None
                        plan.clear()
                        continue
                    forwards_since_check = 0
                x,z,h = pose(current)
                sweep = memory.sweep(x,z,h)
                state,key = sweep["state"],sweep["key"]
                if state=="clear": stats["cached_clear_forwards"] += 1
                if state=="blocked": stats["known_obstacle_vetoes"] += 1
                if state=="unknown":
                    if memory.attempted(key):
                        stats["previous_inconclusive_probe_skipped"] += 1
                    elif budget-t>=3:
                        before = source_generation(memory)
                        memory.mark_attempt(key)
                        stats["new_probe_pairs"] += 1
                        tilted = act(LOOK_DOWN)
                        state = tilted.sweep(x,z,h)["state"]
                        memory = act(LEVEL)
                        history[-1] = current
                        stats["probe_"+state] += 1
                        restored = memory.sweep(x,z,h)
                        if before is not source_generation(tilted) or before is not source_generation(memory) or restored["key"]!=key:
                            stats["map_changed_during_scan"] += 1
                            return done("map_changed_replan_required")
                        if restored["state"]=="blocked": state="blocked"
                        elif state=="clear" and restored["state"]!="clear": state="unknown"
                    else:
                        stats["insufficient_probe_budget"] += 1
                if state=="clear":
                    plan.popleft()
                    memory = act(FORWARD)
                    forwards_since_check += 1
                    break
                reject(state=="blocked")
                retries += 1
                if retries>=2 or t>=budget:
                    return done("no_supported_view")


def load_blocked_inspection(device="cpu",ranker=None):
    from inspection import load_layout_inspection
    if ranker is None:
        sys.path.insert(0,str(ROOT/"joint_train_20261129"))
        from joint_ranker import JointRanker
        ranker = JointRanker()
    return BlockedInspection(load_layout_inspection(device),ranker)
