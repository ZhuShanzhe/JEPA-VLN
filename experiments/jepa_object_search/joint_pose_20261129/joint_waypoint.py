"""Generate and rank joint metric waypoints and observation headings using observed evidence."""
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "blocked_reroute_20261129"))
from grid_policy import known_routes, prefix
from joint_features import describe_joint
from layout_model import encode_current
from layout_paths import axes, path, turns
from new_waypoint import intervening_surface, local_map, occupied_at_sight_height
from observation_actor import assess_plans, box_anchor
from prior_cues_score import visual_input
from reactive_route import position, survey

TURN = math.pi / 6


@dataclass
class Candidate:
    actions: tuple
    family: str
    end: np.ndarray
    yaw: float
    offset: int
    support: float


def translations(patch, xy, yaw, target, remaining):
    raw = {}
    for heading in (-4, -3, -2, -1, 0, 1, 2, 3, 4):
        for length in (1, 2, 3, 4, 5):
            first = turns(heading) + (1,) * length
            if len(first) > remaining:
                continue
            raw[first] = "lateral" if heading else "grid"
            if length in (2, 4):
                for bend in (-3, -2, 2, 3):
                    for next_length in (2, 4):
                        second = first + turns(bend) + (1,) * next_length
                        if len(second) <= remaining:
                            raw[second] = "bent"
    for plan in known_routes(patch, xy, yaw, target, remaining):
        last_forward = len(plan) - tuple(reversed(plan)).index(1)
        raw.setdefault(tuple(plan[:last_forward]), "grid")
    return raw


def candidates(history, target, remaining, patch, memory, excluded):
    xy = position(history[-1])
    yaw = history[-1]["yaw"]
    rotation = axes(yaw)
    visits = np.stack([position(fr) for fr in history])
    headings = np.array([fr["yaw"] for fr in history])
    min_cos = math.cos(math.radians(14))
    options = {}
    sweeps = {}

    def add(plan, family, end, terminal, offset, support):
        if np.any((np.linalg.norm(visits-end,axis=1) < .16) &
                  (np.cos(headings-terminal) > min_cos)):
            return
        if any(np.linalg.norm(point-end) < .16 and
               (angle is None or math.cos(angle-terminal) > min_cos) for point, angle in excluded):
            return
        # The shortest admissible route represents each equivalent observation pose.
        key = (*np.rint((end-xy)/.08).astype(int), round((terminal-yaw)/TURN)%12)
        if key not in options or len(plan) < len(options[key].actions):
            options[key] = Candidate(plan,family,end,terminal,offset,support)

    direct = round((math.atan2(xy[0]-target[0],target[1]-xy[1])-yaw)/TURN)
    for heading in (-1,1,-2,2,-3,3,-4,4,-5,5,6):
        plan = turns(heading)
        if len(plan) <= remaining:
            add(plan, "pure_turn", xy, yaw+heading*TURN, (heading-direct+6)%12-6, 1.)

    for raw, family in translations(patch,xy,yaw,target,remaining).items():
        pts = path(raw) @ rotation + xy
        starts = np.vstack([xy,pts[:-1]])
        centre = np.vstack([pts,(starts+pts)*.5])
        # Every translation is supported by the observed free floor. Unknown low clearance
        # remains a charged query in the execution loop; no shots from candidate poses are used.
        if not np.all(patch.query(centre[:,0],centre[:,1]) == 1):
            continue
        known = 0
        for start, delta in zip(starts,pts-starts):
            key = (*np.round(start,5),*np.round(delta,5))
            if key not in sweeps:
                check = memory.sweep(*start,math.atan2(-delta[0],delta[1]))
                prohibited = check["state"] == "blocked" or (
                    check["state"] == "unknown" and memory.attempted(check["key"]))
                sweeps[key] = prohibited, check["state"] == "clear"
            blocked, clear = sweeps[key]
            if blocked:
                break
            known += int(clear)
        else:
            travel_heading = raw.count(2)-raw.count(3)
            end = pts[-1]
            direct = round((math.atan2(end[0]-target[0],target[1]-end[1])-yaw)/TURN)
            for offset in (0,-1,1):
                plan = raw+turns(direct+offset-travel_heading)
                if len(plan)+2*int(known<len(pts)) <= remaining:
                    add(plan,family,end,yaw+(direct+offset)*TURN,offset,known/len(pts))
    return list(options.values())


@torch.inference_mode()
def choose(grid,context,source_box,source_depth,history,remaining,memory,forbidden,excluded,ranker):
    box_data = box_anchor(source_box,np.asarray(source_depth).squeeze())
    if box_data is None or remaining < 1:
        return {"actions":[],"kind":"no_route","candidates":0}
    xyz, box = box_data
    frame = history[-1]
    xy = position(frame)
    yaw = frame["yaw"]
    patch = local_map(history,memory,forbidden)
    options = candidates(history,xyz[[0,2]],remaining,patch,memory,excluded)
    if options:
        local = (xyz[[0,2]]-xy) @ axes(yaw).T
        anchor = np.array([local[0],xyz[1],local[1]])
        ctx = np.asarray(context,np.float32).copy().ravel()
        ctx[:1024] = grid.previous.encoder.encode([visual_input(frame["rgb"])])[0]
        current = encode_current(ctx,anchor,box)
        features = np.stack([describe_joint(c.actions,patch,xy,yaw,anchor,box) for c in options])
        scores = np.asarray(ranker.score(current,features)).reshape(len(options))
        if not np.isfinite(scores).all():
            raise ValueError("non-finite joint waypoint scores")
        occupied = occupied_at_sight_height(history)
        sight = {}
        for c in options:
            key = tuple(c.end)
            if key not in sight:
                sight[key] = .55 if intervening_surface(c.end,xyz,occupied) else 1.
        support = np.array([c.support for c in options])
        scores = (scores*(.85+.15*support)*[sight[tuple(c.end)] for c in options]
                  - grid.settings["cost_penalty"]*features[:,14])
        ordered = sorted(range(len(options)),key=lambda i:(-scores[i],len(options[i].actions)))
        # Reserve checks for each family, so high-scoring translations that all fail the
        # current depth check do not hide admissible rotations or side approaches.
        order = ordered[:32]
        for family in ("pure_turn","lateral","bent","grid"):
            members = [i for i in ordered if options[i].family==family]
            order.extend(i for i in members[:4] if i not in order)
        okay = np.ones(len(order),bool)
        pcheck = np.ones(len(order),float)
        moving = [j for j,i in enumerate(order) if 1 in options[i].actions]
        if moving:
            prefixes = [prefix(options[order[j]].actions) for j in moving]
            okay[moving],pcheck[moving] = assess_plans(prefixes,frame["depth"],grid.previous.checker)
        accepted = list(np.flatnonzero(okay))
        if accepted:
            j = max(accepted,key=lambda j:(scores[order[j]]*pcheck[j],-len(options[order[j]].actions)))
            idx = order[j]
            chosen = options[idx]
            return {"actions":chosen.actions,"kind":"waypoint","goal":chosen.end,
                    "yaw":chosen.yaw,"family":chosen.family,"offset":chosen.offset,
                    "candidates":len(options)}
    look = survey(history,remaining)["actions"]
    return {"actions":look,"kind":"survey" if look else "no_route","candidates":len(options)}
