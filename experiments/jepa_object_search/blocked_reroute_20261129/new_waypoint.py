"""Select a different, target-facing waypoint after a blocked translation."""
import math
import numpy as np
import torch
from grid_policy import known_routes, prefix
from layout_memory import DX, DZ, LayoutMap
from layout_model import describe, encode_current
from layout_paths import axes, path
from observation_actor import assess_plans, box_anchor
from prior_cues_score import visual_input
from reactive_route import position, survey


def occupied_at_sight_height(history):
    """Sparse observed surfaces in metric x, height above the camera, and z."""
    occupied = set()
    v,u = np.mgrid[2:192:5,2:192:5]
    for frame in history:
        d = np.asarray(frame["depth"]).squeeze()[v,u]
        valid = np.isfinite(d) & (d>.10) & (d<8.)
        depth = d[valid]
        cam = np.column_stack([((u[valid]+.5-96)/96)*depth,depth])
        points = cam@axes(frame["yaw"])+position(frame)
        height = ((96-v[valid]-.5)/96)*depth
        voxels = np.rint(np.column_stack([points[:,0],height,points[:,1]])/.12).astype(int)
        occupied.update(map(tuple,voxels.tolist()))
    return occupied


def intervening_surface(end, target, occupied):
    eye = np.array([end[0],0.,end[1]])
    direction = target-eye
    dist = np.linalg.norm(direction)
    if dist<=.55: return False
    # Leave margins at the camera and at the target; the target's own surface is not an occluder.
    offsets = np.arange(.20,dist-.35,.08)[:,None]
    samples = np.rint((eye+direction*(offsets/dist))/.12).astype(int)
    return any(tuple(sample) in occupied for sample in samples.tolist())


def local_map(history, memory, forbidden):
    frame = history[-1]
    patch = LayoutMap.from_depth_history(history, episode=frame.get("episode", "local-inspection"),
                                         floor=frame.get("floor", 0),
                                         frame_id=frame.get("frame_id", len(history)-1),
                                         external=frame.get("layout_patch"))
    xx, zz = patch.cx+DX, patch.cz+DZ
    evidence = memory.query(xx, zz)
    patch.cells[evidence == 2] = 2
    # Actual occupied base positions witness free space along a previously traversed corridor.
    for past in history:
        travelled = (xx-past["x"])**2 + (zz-past["z"])**2 <= .15**2
        patch.cells[travelled & (patch.cells == 0)] = 1
    for (x, z), reason in list(forbidden.items()):
        if reason is not None:
            backing, pose = reason
            if backing is not getattr(memory,"world",memory) or memory.sweep(*pose)["state"] == "clear":
                del forbidden[x,z]
                continue
        patch.cells[(xx-x)**2+(zz-z)**2 < .145**2] = 2
    return patch


def candidates(history, target, remaining, patch, memory, excluded):
    current = history[-1]
    xy = position(current)
    yaw = current["yaw"]
    visits = np.array([position(f) for f in history])
    plans = []
    support = []
    cache = {}
    for p in known_routes(patch, xy, yaw, target, remaining):
        pts = path(p)@axes(yaw)+xy
        end = pts[-1]
        if np.min(np.linalg.norm(visits-end, axis=1)) < .21:
            continue
        if any(np.linalg.norm(point-end)<.23 for point in excluded):
            continue
        legs = np.diff(np.vstack([xy,pts]), axis=0)
        evidence = []
        for start,delta in zip(pts-legs, legs):
            # Cache only numerically identical swept positions within this synchronous map.
            key = (*np.round(start,5),*np.round(delta,5))
            if key not in cache:
                heading = math.atan2(-delta[0],delta[1])
                check = memory.sweep(*start, heading)
                prohibited = check["state"]=="blocked" or (check["state"]=="unknown" and memory.attempted(check["key"]))
                cache[key] = (prohibited, check["state"]=="clear")
            prohibited, clear = cache[key]
            if prohibited:
                break
            evidence.append(clear)
        else:
            unknown = len(evidence)-sum(evidence)
            # Only the first uncertain translation is guaranteed to cost a scan. Further checks
            # depend on the footprint exposed by that scan and by subsequent level frames.
            if len(p)+2*int(unknown>0)>remaining:
                continue
            plans.append(p)
            support.append(sum(evidence)/len(evidence))
    return plans, np.array(support)


@torch.inference_mode()
def choose(grid, context, source_box, source_depth, history, remaining, memory, forbidden, excluded, ranker):
    source = box_anchor(source_box, np.asarray(source_depth).squeeze())
    if source is None or remaining < 1:
        return {"actions":[], "kind":"no_route"}
    xyz, box = source
    frame = history[-1]
    xy = position(frame)
    yaw = frame["yaw"]
    patch = local_map(history, memory, forbidden)
    plans, support = candidates(history,xyz[[0,2]],remaining,patch,memory,excluded)
    if plans:
        local = (xyz[[0,2]]-xy)@axes(yaw).T
        anchor = np.array([local[0], xyz[1], local[1]])
        ctx = np.asarray(context, np.float32).copy().ravel()
        ctx[:1024] = grid.previous.encoder.encode([visual_input(frame["rgb"])])[0]
        current = encode_current(ctx,anchor,box)
        features = np.stack([describe(p,patch,xy,yaw,anchor,box) for p in plans])
        if ranker is None:
            mat = np.column_stack((np.repeat(current[None],len(plans),axis=0),features))
            _, logits = grid.net(((torch.from_numpy(mat.astype(np.float32))-grid.mu)/grid.sd).clamp(-6,6))
            prob = torch.sigmoid(logits).numpy()
            scores = prob[:,1]*prob[:,0]**grid.settings["alpha"]
        else:
            scores = np.asarray(ranker.score(current, features)).reshape(len(plans))
        # Preserve preference for a visible same-instance view. Among similar views prefer
        # routes already covered by low evidence, then shorter approaches.
        measured = occupied_at_sight_height(history)
        blocked_sight = np.array([intervening_surface(path(p)[-1]@axes(yaw)+xy,xyz,measured)
                                  for p in plans])
        # A previously observed surface at the predicted viewing-ray height weakens the
        # viewing evidence. Missing depth and low floor obstacles do not prove occlusion.
        scores = scores*(.85+.15*support)*np.where(blocked_sight,.55,1.) - grid.settings["cost_penalty"]*features[:,-2]
        order = sorted(range(len(plans)), key=lambda i:(-scores[i], len(plans[i])))[:36]
        early = [prefix(plans[i]) for i in order]
        okay, pcheck = assess_plans(early,frame["depth"],grid.previous.checker)
        admissible = [j for j,ok in enumerate(okay) if ok]
        if admissible:
            j = max(admissible,key=lambda j:(scores[order[j]]*float(pcheck[j]),-len(plans[order[j]])))
            p = plans[order[j]]
            return {"actions":p,"kind":"waypoint","goal":path(p)[-1]@axes(yaw)+xy,
                    "yaw":yaw+(p.count(2)-p.count(3))*math.pi/6,
                    "candidates":len(plans)}
    look = survey(history,remaining)["actions"]
    return {"actions":look, "kind":"survey" if look else "no_route","candidates":len(plans)}
