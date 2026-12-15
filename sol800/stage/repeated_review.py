"""Associate repeated observations independently of the current navigation stage.
Borrow a useful native move first. Never take over reporting, recovery or passage.
"""
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np


PAIR_STEPS = 12
PENDING_STEPS = 4
OPEN = {"waiting", "unmapped", "remembered"}


@dataclass(eq=False)
class Sighting:
    frame_id: int
    step: int
    scope: int
    point: np.ndarray
    pose: np.ndarray
    hfov: float
    box: np.ndarray
    raw_hash: str


def project(point, pose, hfov):
    at = pose[:3, :3].T @ (point - pose[:3, 3])
    if not np.isfinite(at).all() or at[2] <= .18:
        return None
    focal = .5 / math.tan(math.radians(hfov) / 2)
    return .5 + focal * at[:2] / at[2], float(at[2])


def make_sighting(bundle, *, frame_id, xy, box, raw_hash, scope):
    """The caller binds the exact original RGB to this measured RGB-D frame."""
    from metric_instance_geometry import target_ray, transform_point

    if bundle is None or bundle.measured_pose is None or not raw_hash or type(frame_id) is not int:
        return None
    rect = np.asarray(box, dtype=float)
    uv = np.asarray(xy, dtype=float) / 1000
    pose = np.asarray(bundle.measured_pose, dtype=float)
    if (rect.shape != (4,) or uv.shape != (2,) or pose.shape != (4, 4)
            or not np.isfinite(np.r_[rect, uv, pose.ravel(), bundle.hfov]).all()
            or not 0 < bundle.hfov < 180):
        return None
    extent = rect[2:] - rect[:2]
    if (np.any(rect < 0) or np.any(rect > 1) or np.any(extent < .006)
            or np.prod(extent) > .09 or np.any(uv < rect[:2]) or np.any(uv > rect[2:])):
        return None
    h, w = bundle.depth_mm.shape
    ray = target_ray(bundle, xy, rect * [w, h, w, h])
    if ray is None:
        return None
    return Sighting(frame_id, int(bundle.step), int(scope), transform_point(pose, ray),
                    pose.copy(), float(bundle.hfov), rect.copy(), raw_hash)


def _same_surface(a, b):
    for observed, other in ((a, b), (b, a)):
        prediction = project(other.point, observed.pose, observed.hfov)
        if prediction is None:
            return False
        uv, z = prediction
        # Five native pixels accommodate ray quantisation without treating
        # adjacent nonoverlapping small objects as interchangeable.
        tolerance = np.minimum(.010, .20 * (observed.box[2:] - observed.box[:2]))
        if np.any(uv < observed.box[:2] - tolerance) or np.any(uv > observed.box[2:] + tolerance):
            return False
        if np.linalg.norm(a.point - b.point) > min(.24, .09 + .055 * z):
            return False
    return True


def same_region(a, b):
    """Two independent, spatially separated views with mutual reprojection."""
    if (a is None or b is None or a.frame_id == b.frame_id or a.raw_hash == b.raw_hash
            or a.scope != b.scope or not 0 < abs(a.step - b.step) <= PAIR_STEPS):
        return False
    baseline = np.linalg.norm(a.pose[:3, 3] - b.pose[:3, 3])
    return .18 <= baseline <= 2.0 and _same_surface(a, b)


def _visible(point, bundle):
    if bundle is None or bundle.measured_pose is None:
        return None
    pixel = project(point, bundle.measured_pose, bundle.hfov)
    if pixel is None:
        return None
    uv, z = pixel
    if np.any(uv < .025) or np.any(uv > .975):
        return None
    h, w = bundle.depth_mm.shape
    x, y = np.floor(uv * [w, h]).astype(int)
    patch = bundle.depth_mm[max(0, y-3):y+4, max(0, x-3):x+4].astype(float) * .001
    if np.count_nonzero((patch > 0) & (abs(patch-z) <= .075 + .035*z)) < 8:
        return None
    return uv, z


def protect_at_landing(sighting, bundle, site):
    """Keep an old ticket only with live depth support on the landing side."""
    if site is None or _visible(sighting.point, bundle) is None:
        return False
    origin, inward = site
    floor_point = sighting.point[[0, 2]] * [1, -1]
    return bool((floor_point - origin) @ inward > .20)


def motion_available(agent, obs, *, borrow=False):
    """Registered instances, recovery, current reviews and safe passage own their actions."""
    now = int(obs.step_count)
    busy = ("_pending_resume", "_active_review", "_inbox", "_va_job", "_approach",
            "_adjusting", "_door_track", "_cue_ready_instances", "_returning",
            "_early_return", "_acquire_lease", "_review_yield", "_nav_recovery_queue",
            "_explore_recovery_queue", "_explore_recovery_stage", "_blocked_owner_handoff_pending")
    return (now + 1 < int(obs.max_steps) and not agent._last_motion_failed
            and getattr(agent, "mode", "explore") == "explore"
            and getattr(agent, "target_instance_id", None) is None
            and getattr(agent, "target_point", None) is None
            and getattr(agent, "_adjust_owner", None) is None
            and not any(getattr(agent, k, None) for k in busy)
            and (borrow or not getattr(agent, "_scanning", False))
            and getattr(agent, "_review_yield_step", -1) < now
            and not agent._motion_protected(obs) and not agent._registered_leg()
            and sum(t >= now - 23 for t in agent._relook_action_steps) < 10)


def _next_pose(pose, action):
    result = pose.copy()
    if action == 1:
        heading = pose[:3, 2].copy()
        heading[1] = 0
        length = np.linalg.norm(heading)
        if length < .1:
            return None
        result[:3, 3] += .25 * heading / length
        return result
    angle = math.radians(30 if action in (2, 4) else -30)
    c, s = math.cos(angle), math.sin(angle)
    if action in (2, 3):
        turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        result[:3, :3] = turn @ pose[:3, :3]
    else:
        tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        result[:3, :3] = pose[:3, :3] @ tilt
        if abs(result[1, 2]) > math.sin(math.radians(65)):
            return None
    return result


def _projected_corners(sighting, pose, hfov):
    anchor = project(sighting.point, sighting.pose, sighting.hfov)
    if anchor is None:
        return None
    l, t, r, b = sighting.box
    source = np.array([[l, t], [r, t], [r, b], [l, b]])
    focal = .5 / math.tan(math.radians(sighting.hfov) / 2)
    rays = np.column_stack(((source-.5)/focal, np.ones(4))) * anchor[1]
    world = rays @ sighting.pose[:3, :3].T + sighting.pose[:3, 3]
    pixels = [project(p, pose, hfov) for p in world]
    if any(p is None for p in pixels):
        return None
    uv = np.array([p[0] for p in pixels])
    if np.any(uv < .025) or np.any(uv > .975):
        return None
    return uv


def footprint(sighting, pose, hfov):
    """Project the source envelope at the measured depth of its pointed surface."""
    uv = _projected_corners(sighting, pose, hfov)
    if uv is None:
        return None
    x, y = uv.T
    area = .5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    return float(area), float(np.linalg.norm(uv.mean(axis=0)-.5))


def detail_crop(raw, sighting, bundle):
    """Extract an unmarked enlargement from this exact native RGB frame."""
    import cv2

    corners = _projected_corners(sighting, bundle.measured_pose, bundle.hfov)
    if corners is None or not raw:
        return None
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    a, b = corners.min(axis=0), corners.max(axis=0)
    pad = b - a
    left, top = np.floor(np.maximum(0, a-pad) * [w,h]).astype(int)
    right, bottom = np.ceil(np.minimum(1, b+pad) * [w,h]).astype(int)
    if min(right-left, bottom-top) < 8:
        return None
    patch = image[top:bottom, left:right]
    scale = min(4., 384/max(patch.shape[:2]))
    if scale > 1:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    ok, encoded = cv2.imencode(".png", patch)
    if not ok:
        return None
    bounds = np.rint(1000*np.array([left/w, top/h, right/w, bottom/h])).astype(int).tolist()
    return encoded.tobytes(), bounds


def phase(agent):
    """Diagnostics only. Eligibility does not depend on these labels."""
    if getattr(agent, "_door_track", None):
        return "crossing"
    if getattr(agent, "_scanning", False):
        return "scan"
    leg = getattr(getattr(agent, "_xm", None), "leg", None)
    if not leg:
        return "room"
    return next((k for k in ("local_extension", "level_branch", "backtracking") if leg.get(k)), "exit")


def native_view_improving(a, b):
    from sightline_relook import framing_score, predicted_improvement

    return predicted_improvement(framing_score(b.box), framing_score(a.box))


def _larger(before, after):
    from sightline_relook import predicted_improvement

    return bool(before and after and predicted_improvement(math.sqrt(after[0]), math.sqrt(before[0])))


def rank_views(sighting, bundle, clear, prior=None):
    if _visible(sighting.point, bundle) is None:
        return {}
    now = footprint(sighting, bundle.measured_pose, bundle.hfov)
    if not now:
        return {}
    ranks = {}
    for action in (1, 2, 3, 4, 5):
        if action == 1 and not clear:
            continue
        pose = _next_pose(bundle.measured_pose, action)
        at = project(sighting.point, pose, bundle.hfov) if pose is not None else None
        frame = footprint(sighting, pose, bundle.hfov) if at is not None else None
        if not frame or at[1] < .55 or (prior is not None and not _larger(prior, frame)):
            continue
        # Rotation away from the object can enlarge the pinhole projection at
        # the image margin without increasing native detail on the surface.
        if action != 1 and frame[1] >= now[1] - .025:
            continue
        size_gain = math.log(frame[0] / now[0])
        framing_gain = now[1] - frame[1]
        if size_gain > .045 or (size_gain >= -.02 and framing_gain > .10):
            ranks[action] = size_gain + .15 * framing_gain
    return ranks


def _existing_menu_hint(agent, obs, job, detail, fields):
    """Read an already presented native menu. The mapper verifies both RGB digests."""
    import cv2

    fid, digest = detail["fid"], detail["digest"]
    projected = detail["projected"]
    overlay_hash = fields.get("overlay_sha256")
    rows = {m["mask_id"] for m in fields.get("masks", ()) if type(m.get("mask_id")) is int}

    def note(status, **extra):
        agent._route_log(obs, "repeated_review_projected_menu", frame=fid, source_frame=detail["source_frame"],
                         status=status, xy=projected["xy"], projected_box=projected["box"], **extra)

    if (not rows or not overlay_hash or fields.get("rgb_sha256") != digest
            or job.get("step") != int(obs.step_count) or not job.get("rgb")
            or sha256(job["rgb"]).hexdigest() != digest
            or (job.get("retained_pre_turn") or {}).get("reference") != detail["reference"]):
        note("native_menu_unbound")
        return
    packet = dict(cmd="projected_sam_menu", frame_id=fid, rgb_hash=digest,
                  overlay_hash=overlay_hash, **projected)
    try:
        check, cut = agent.client._request(packet)
    except (OSError, TimeoutError, RuntimeError, EOFError) as error:
        note("mapper_unavailable", error=type(error).__name__)
        return
    if (not check.get("found") or check.get("status") != "existing" or check.get("frame_id") != fid
            or check.get("rgb_hash") != digest or check.get("overlay_hash") != overlay_hash
            or not cut or sha256(cut).hexdigest() != check.get("isolated_hash")):
        note(check.get("reason", "unbound_mask"))
        return
    mid = check.get("mask_id")
    if type(mid) is not int or mid not in rows:
        note("id_missing_from_native_menu")
        return
    focus = detail_crop(cut, detail["sighting"], detail["bundle"])
    panel = None
    if focus is not None and focus[1] == detail["box"]:
        left = cv2.imdecode(np.frombuffer(detail["image"],np.uint8),cv2.IMREAD_COLOR)
        right = cv2.imdecode(np.frombuffer(focus[0],np.uint8),cv2.IMREAD_COLOR)
        if left is not None and right is not None and left.shape == right.shape:
            ok, encoded = cv2.imencode(".png",np.concatenate((left,right),axis=1))
            if ok:
                panel = encoded.tobytes()
    note("reused", mask_id=mid, overlay_sha256=overlay_hash, mask_rgb_sha256=check["isolated_hash"],
         native_point_iou=check["mask_iou"], fraction_inside_projected_box=check["existing_region_coverage"])
    return dict(mid=mid, overlay_hash=overlay_hash, panel=panel)


class RepeatedReview:
    def _repeat_state(self, obs):
        owner = (str(obs.episode_id), str(obs.goal_text), id(self.instance_store))
        if owner != getattr(self, "_repeat_owner", None):
            self._repeat_owner = owner
            self._repeat_seen = []
            self._repeat_spent = []
            self._repeat_pending = []
            self._repeat_active = None
            self._repeat_served = set()
            self._repeat_waiting_native = {}
            self._repeat_collect = None
            self._repeat_detail = None

    def _route_log(self, obs, event, **fields):
        if event in {"queued_relook_started", "reacquire_interrupt", "point_relook",
                     "arrival_recheck_reference", "preserved_relook_review", "cue_pick",
                     "native_proposal"} and obs is not None and not getattr(self, "_repeat_handling", False):
            self._repeat_state(obs)
            for name in ("frame", "frame_id", "source_frame", "fresh_frame"):
                if type(fields.get(name)) is int:
                    self._repeat_served.add(fields[name])
        return super()._route_log(obs, event, **fields)

    def _note(self, obs, event, job, **fields):
        detail = getattr(self, "_repeat_detail", None)
        if (event == "cue_review" and detail and job.get("fid") == detail["fid"]
                and detail.get("projected") and not detail.get("checked_menu")):
            detail["checked_menu"] = True
            detail["menu"] = _existing_menu_hint(self, obs, job, detail, fields)
        return super()._note(obs, event, job, **fields)

    def _chat(self, obs, job, kind, prompt, images):
        from unselected_relook import observation_key, relook_hint

        fid = job.get("fid")
        detail = getattr(self, "_repeat_detail", None)
        if detail and detail["fid"] == fid and kind in ("native_cue_select", "relook_point_proposal"):
            raw = dict(images).get("source_frame" if kind == "native_cue_select" else "actual")
            reference = (job.get("retained_pre_turn") or {}).get("reference")
            if (raw and sha256(raw).hexdigest() == detail["digest"] and reference == detail["reference"]
                    and (kind != "relook_point_proposal" or dict(images).get("original") == reference)):
                menu = detail.get("menu") if kind == "native_cue_select" else None
                overlay = dict(images).get(f"som_{fid}")
                if menu and (not overlay or sha256(overlay).hexdigest() != menu["overlay_hash"]):
                    menu = None
                panel = menu.get("panel") if menu else None
                proposed = [*images, ("current_region_detail", panel or detail["image"])]
                mandatory = [("earlier_clue_rgb", reference)] if kind == "native_cue_select" else []
                required = [*proposed, *mandatory]
                supplied = len(self.vlm._image_parts(required)) == len(required)
                if supplied:
                    images = proposed
                    if panel:
                        prompt += (f"\nThe current_region_detail shows two views of the same current crop "
                                   f"{detail['box']} in full-image 0–1000 coordinates. The left half is "
                                   "the unmarked original enlargement. The right half shows only the actual "
                                   f"pixels of current native mask {menu['mid']} on neutral gray.")
                    else:
                        prompt += (f"\nThe unmarked current_region_detail enlarges the current original at "
                                   f"{detail['box']} in full-image 0–1000 coordinates. Use it to inspect the "
                                   "visible object and its boundary. The crop itself is only a location aid. "
                                   "Use the full current image for numbered masks and all point coordinates. "
                                   "A neighboring support or backdrop does not own the object.")
                if menu:
                    prompt += (f"\nCurrent native region {menu['mid']} overlaps the earlier localized surface "
                               "after reprojection. Compare its own pixels with the original and every "
                               "available numbered region. Select it only if its pixels themselves depict "
                               "the requested object. Choose another region or none whenever warranted.")
                    delivered = self.vlm._image_parts([*images, *mandatory])
                    self._route_log(obs, "repeated_review_projected_presented", frame=fid, mask_id=menu["mid"],
                                    overlay_sha256=menu["overlay_hash"], isolated_crop_included=bool(supplied and panel),
                                    image_labels=[part[0] for part in delivered])
        watch = getattr(self, "_repeat_waiting_native", {}).get(fid)
        cids = job.get("cids") or []
        cid = cids[0] if cids else None
        collect = (kind == "native_cue_appearance" and watch and watch.get("source") is None
                   and self._cue_known.get((fid, watch["mid"])) == cid and cid is not None
                   and self._proposal_queue.get(cid, {}).get("frame_id") == fid and job.get("rgb")
                   and sha256(job["rgb"]).hexdigest() == watch["digest"])
        if collect:
            previous = self._repeat_collect
            self._repeat_collect = (job, [])
            try:
                answer = super()._chat(obs, job, kind, prompt, images)
                hints = self._repeat_collect[1]
            finally:
                self._repeat_collect = previous
            if isinstance(answer, dict) and answer.get("verdict") in ("ACCEPT", "UNCERTAIN", "REJECT"):
                if answer["verdict"] == "REJECT" and answer.get("ownership") == "adjacent_only" and len(hints) == 1:
                    watch.update(cid=cid, source=hints[0])
                else:
                    self._repeat_waiting_native.pop(fid, None)
                    self._route_log(obs, "repeated_review_native_settled", frame=fid, mask=watch["mid"],
                                    cid=cid, verdict=answer["verdict"], ownership=answer.get("ownership"))
        else:
            answer = super()._chat(obs, job, kind, prompt, images)
        if not isinstance(answer, dict):
            return answer
        if job.get("retained_pre_turn"):
            if kind == "native_cue_select":
                assessment = answer.get("relook_assessment") or {}
                negative = ("wrong_category", "wrong_attribute", "clear_nonobject")
                if isinstance(assessment, dict) and (assessment.get("same_reference") is False
                        or assessment.get("verdict") == "excluded" or assessment.get("reason_code") in negative):
                    job["repeat_point_veto"] = True
                job["repeat_same_unresolved"] = (isinstance(assessment, dict)
                    and assessment.get("same_reference") is True
                    and assessment.get("verdict") in ("insufficient", "uncertain")
                    and assessment.get("clear_physical_evidence") is False)
                job["repeat_uncertain"] = job["repeat_same_unresolved"] and answer.get("selected") == []
            if kind == "relook_point_proposal" and (answer.get("same_object") is not True or
                    answer.get("diagnostic") is not False or answer.get("assessment") == "definitely_not_target"
                    or answer.get("evidence_action") == "exclude"):
                job["repeat_point_veto"] = True
            return answer
        if (kind != "native_cue_select" or answer.get("selected") != []
                or not isinstance(answer.get("relook"), list) or job.get("retained_return")
                or int(obs.step_count) != job.get("step") or getattr(obs, "goal_type", None) == "image"):
            return answer
        for item in answer["relook"][:2]:
            hint = relook_hint(item, set())
            if hint and hint["mask_id"] is None:
                key = observation_key(dict(hint, frame=job["fid"]))
                self._repeat_nomination(obs, self._hint_pool().get(key))
        return answer

    def _store_relook_hint(self, obs, job, hint, rgb, overlay=None):
        from unselected_relook import observation_key

        result = super()._store_relook_hint(obs, job, hint, rgb, overlay)
        collector = getattr(self, "_repeat_collect", None)
        if collector and job is collector[0] and hint.get("mask_id") is None and overlay is None:
            source = self._hint_pool().get(observation_key(dict(hint, frame=job["fid"])))
            if (source and source.get("intake") == "sol_without_sam" and source.get("orig") == rgb
                    and source.get("raw_hash") == sha256(rgb).hexdigest()):
                collector[1].append(source)
        return result

    def _repeat_nomination(self, obs, source):
        self._repeat_state(obs)
        if source is None or source.get("status") not in OPEN:
            return
        now = int(obs.step_count)
        bundle = self._bind_source_bundle(source)
        area = getattr(self, "_area_cut", -1)
        if bundle is None or not max(area, now-PAIR_STEPS) <= bundle.step <= now:
            return
        newest = make_sighting(bundle, frame_id=source["frame"], xy=source.get("xy"),
                               box=source.get("box"), raw_hash=source["raw_hash"], scope=area)
        if newest is None:
            return
        self._repeat_seen = [(s, j, context) for s, j, context in self._repeat_seen
                             if s.scope == area and now-s.step <= PAIR_STEPS]
        if any(s.frame_id == newest.frame_id and np.array_equal(s.box, newest.box)
               for s, _, _ in self._repeat_seen):
            return
        matches = [(s, j, context) for s, j, context in self._repeat_seen
                   if same_region(s, newest) and s.frame_id not in self._repeat_served
                   and j.get("status") in OPEN]
        stage = phase(self)
        self._repeat_seen.append((newest, source, stage))
        self._route_log(obs, "repeated_review_sighting", frame=newest.frame_id, stage=stage,
                        eligible_matches=len(matches))
        if not matches or any(_same_surface(s, newest) for s in self._repeat_spent):
            return
        if any(_same_surface(t["new"], newest) for t in self._repeat_pending):
            return
        old, first, previous = max(matches, key=lambda matched: matched[0].step)
        if native_view_improving(old, newest) or newest.frame_id in self._repeat_served:
            return
        ticket = dict(old=old, new=newest, sources=(first, source), until=now+PENDING_STEPS,
                      deadline=now+PAIR_STEPS, attempt=1)
        self._repeat_pending.append(ticket)
        self._route_log(obs, "repeated_review_pending", frames=[old.frame_id, newest.frame_id],
                        source_steps=[old.step, newest.step], stages=[previous, stage],
                        separation_m=round(float(np.linalg.norm(old.point-newest.point)), 3))

    def _repeat_closed(self, ticket, allow_archive):
        from hashlib import sha256

        for source, sight in zip(ticket["sources"], (ticket["old"], ticket["new"])):
            status = source.get("status")
            if status not in OPEN and not (allow_archive and status == "archived_area"):
                return True
            if (not source.get("orig") or sha256(source["orig"]).hexdigest() != sight.raw_hash
                    or sight.frame_id in self._repeat_served or self._linked_instance(source) is not None
                    or self._retire(self._last_observation, source, "repeated_review")
                    or source.get("queue_group") in self._review_closed
                    or self._review_budget(source)["closed"]):
                return True
        return False

    def _repeat_prune(self, obs):
        """Pause the short window while higher-priority work owns motion, with a hard TTL."""
        now = int(obs.step_count)
        bundle = self._capture_geometry.get(now)
        for ticket in self._repeat_pending.copy():
            newest = ticket["new"]
            crossed = newest.scope != getattr(self, "_area_cut", -1)
            reason = None
            if now > ticket["until"]:
                reason = "expired"
            elif crossed and not protect_at_landing(newest, bundle, getattr(self, "_site", None)):
                reason = "outside_landing"
            elif self._repeat_closed(ticket, crossed):
                reason = "settled"
            if reason:
                self._repeat_pending[:]=[item for item in self._repeat_pending if item is not ticket]
                self._route_log(obs, "repeated_review_released", source_frame=newest.frame_id, reason=reason)
            elif not motion_available(self, obs) and ticket.get("paused") != now:
                ticket["paused"] = now
                ticket["until"] = min(ticket["deadline"], ticket["until"] + 1)

    def _repeat_action(self, obs, native, branch=None, *, borrow=False):
        if not self._repeat_pending or self._repeat_active is not None:
            return None
        self._repeat_prune(obs)
        now = int(obs.step_count)
        bundle = self._capture_geometry.get(now)
        if bundle is None or not motion_available(self, obs, borrow=borrow):
            return None
        for ticket in self._repeat_pending.copy():
            newest = ticket["new"]
            # Leave the ordinary controller its first chance to improve the view.
            if native is None and now == newest.step:
                continue
            groups = getattr(self, "_cue_groups", ())
            keys = {j.get("queue_group") for j in ticket["sources"]}
            if any(type(k) is int and 0 <= k < len(groups) and
                   (groups[k].used >= groups[k].ceiling or
                    getattr(self, "_review_group_deferred", {}).get(k, -1) > now) for k in keys):
                continue
            prior = ticket.get("prior_footprint")
            options = rank_views(newest, bundle, self._evidence_parallax_clear(obs), prior)
            if borrow and native not in options:
                continue
            if branch and prior is not None and native not in options and now < ticket["until"]:
                # If the unchanged next two route actions should obtain enough
                # detail, let the original controller take the first one.
                first = _next_pose(bundle.measured_pose, native) if bundle is not None else None
                path = branch.get("path", ())
                later = _next_pose(first, path[0]) if first is not None and path else None
                if later is not None and _larger(prior, footprint(newest, later, bundle.hfov)):
                    self._route_log(obs, "repeated_review_wait_for_route", source_frame=newest.frame_id,
                                    native_action=native, next_route_action=path[0], until=ticket["until"])
                    continue
            if not options:
                continue
            source = ticket["sources"][1]
            preferred = None
            if not borrow and newest.step == now and any(action != 1 for action in options):
                lease_source = dict(source, queue_group=("repeated", newest.frame_id))
                preferred = self._jepa_acquire_turn(obs, source["orig"], source["box"],
                                                    {"original": lease_source})
            best = max(options, key=options.get)
            # Prefer a useful scheduled move within five percent of the best
            # estimated footprint. Retain JEPA for comparable reframing options.
            equivalent = {k for k,v in options.items() if options[best]-v <= math.log(1.05)}
            action = (native if borrow or native in equivalent or (prior is not None and native in options)
                      else preferred if preferred in equivalent else best)
            self._repeat_pending[:]=[item for item in self._repeat_pending if item is not ticket]
            self._repeat_active = ticket
            ticket.update(issued=now, action=action, native=native, pose=bundle.measured_pose.copy(),
                          dispatches=ticket.get("dispatches", 0)+1, executed=False)
            if action != native:
                self._pause_branch(obs, getattr(self, "_active_frontier_key", None))
            predicted = footprint(newest, _next_pose(bundle.measured_pose, action), bundle.hfov)
            self._route_log(obs, "repeated_review_action", frames=[ticket["old"].frame_id, newest.frame_id],
                            action=action, route_action=native, extra_action=action!=native, stage=phase(self),
                            attempt=ticket["attempt"], scores=options, jepa=preferred, source_step=newest.step,
                            current_area_fraction=footprint(newest, bundle.measured_pose, bundle.hfov)[0],
                            predicted_area_fraction=predicted[0])
            return action
        return None

    def _record_and_update(self, obs, action):
        # All controllers meet here, after any obstacle veto. Never replace an
        # issued motion or charge the normal route for sharing its observation.
        result = super()._record_and_update(obs, action)
        self._repeat_state(obs)
        actual = getattr(self, "_guarded_action", None)
        actual = int(action if actual is None else actual)
        if actual in (1, 2, 3, 4, 5):
            self._repeat_action(obs, actual, borrow=True)
        return result

    def _explore_action(self, obs):
        self._repeat_state(obs)
        # With a planned leg the adapter below can compare against the actual
        # route command. Free exploration has no controller cursor to roll back.
        if self._repeat_pending and not getattr(getattr(self, "_xm", None), "leg", None):
            # There is a gap between the room controller selecting an exit
            # and the exit navigator taking ownership. During that hand-off
            # the room is still in 'explore'. Respect the latest live
            # coverage preference, but still borrow useful route motion in
            # _record_and_update. Don't ask the planner to recompute coverage.
            stamp = getattr(self, "_p_event", -1)
            step = int(obs.step_count)
            if (getattr(self, "_p_flag", False) and isinstance(stamp, int)
                    and max(0, step - PENDING_STEPS, getattr(self, "_area_cut", -1)) <= stamp <= step):
                self._route_log(obs, "repeated_review_yield_exit_priority",
                                preference_step=stamp, waiting=len(self._repeat_pending))
                return super()._explore_action(obs)
            choice = self._repeat_action(obs, None)
            if choice is not None:
                return choice
        return super()._explore_action(obs)

    def _door_action(self, obs):
        self._repeat_state(obs)
        now = int(obs.step_count)
        active = self._repeat_active
        if active is not None and active["issued"] == now and motion_available(self, obs):
            return active["action"]
        mem = getattr(self, "_xm", None)
        leg = getattr(mem, "leg", None)
        native = super()._door_action(obs)
        if not self._repeat_pending or active is not None:
            return native
        owner = (leg and leg is mem.leg and native in (1,2,3) and leg.get("last")
                 and leg["last"][0] == now and leg["cmd"] == native
                 and not getattr(self, "_va_job", None) and not getattr(self, "_door_track", None))
        if not owner:
            return native
        result = self._repeat_action(obs, native, leg)
        if result is None or result == native:
            return native
        # The native tick validated the route but its chosen action is being
        # replaced. Keep the world-space destination and replan from the next
        # measured pose without counting the unsent action or a false collision.
        leg["last"] = None
        leg["path"] = ()
        leg["cmd"] = None
        leg["used"] = max(0, leg.get("used", 1)-1)
        leg["stale"] = max(0, leg.get("stale", 0)-1)
        mem.answer = result
        return result

    def _sample_frame(self, obs):
        self._repeat_state(obs)
        if self._repeat_pending:
            self._repeat_prune(obs)
        ticket = self._repeat_active
        if not ticket or int(obs.step_count) <= ticket["issued"]:
            return super()._sample_frame(obs)
        newest = ticket["new"]
        now = int(obs.step_count)
        actual = getattr(obs, "previous_action", None)
        reason, frame = "action_changed", None
        bundle = self._capture_geometry.get(now)
        if not ticket["executed"] and actual == ticket["action"] and now == ticket["issued"] + 1:
            pose = bundle.measured_pose if bundle is not None else None
            if pose is None:
                reason = "no_pose_receipt"
            else:
                old = ticket["pose"]
                if actual == 1:
                    moved = np.linalg.norm((pose[:3, 3]-old[:3, 3])[[0, 2]]) > .12
                else:
                    cosine = (np.trace(old[:3, :3].T @ pose[:3, :3])-1)/2
                    moved = cosine < math.cos(math.radians(15))
                reason = "motion_failed"
                if moved and not self._last_motion_failed:
                    ticket["executed"] = True
                    if ticket["action"] != ticket["native"]:
                        if ticket["issued"] not in self._relook_action_steps:
                            self._relook_action_steps.append(ticket["issued"])
                            key = ticket["sources"][1].get("queue_group")
                            groups = getattr(self, "_cue_groups", ())
                            if type(key) is int and 0 <= key < len(groups):
                                groups[key].used += 1
                    if ticket["attempt"] == 1:
                        self._repeat_spent.append(newest)
        if ticket["executed"]:
            crossed = newest.scope != getattr(self, "_area_cut", -1)
            if crossed and not protect_at_landing(newest, bundle, getattr(self, "_site", None)):
                reason = "outside_landing"
            elif (self._repeat_closed(ticket, crossed) or self._registered_leg() or self._inbox
                    or self._active_review or getattr(self, "_approach", None)):
                reason = "settled"
            elif _visible(newest.point, bundle) is None:
                reason = "out_of_view"
            elif ticket["attempt"] == 2 and not _larger(ticket["prior_footprint"],
                    footprint(newest, bundle.measured_pose, bundle.hfov)):
                reason = "gain_not_observed"
            else:
                frame, reason = self._repeat_handoff(obs, ticket)
                if frame is None and now == ticket["issued"]+1:
                    self._route_log(obs, "repeated_review_capture_deferred", source_frame=newest.frame_id,
                                    requested_step=ticket["issued"], reason=reason)
                    return super()._sample_frame(obs)
        elif now <= ticket["until"] and ticket["dispatches"] < 2:
            self._repeat_pending.append(ticket)
        self._repeat_active = None
        first_view = None
        if frame is not None:
            job = self._cue_frames.get(frame, {})
            first_view = footprint(newest, bundle.measured_pose, bundle.hfov)
            prior = job.get("retained_pre_turn") or {}
            if (ticket["attempt"] == 1 and reason == "submitted_for_native_review" and first_view
                    and job.get("repeat_same_unresolved") and not job.get("repeat_point_veto")
                    and type(prior.get("source_match")) is int and prior.get("digest")):
                self._repeat_waiting_native[frame] = dict(ticket=ticket, mid=prior["source_match"],
                    digest=prior["digest"], step=now, until=now+2, source=None)
                self._route_log(obs, "repeated_review_wait_native", frame=frame, mask=prior["source_match"],
                                until=now+2, original_frames=[ticket["old"].frame_id, newest.frame_id])
            if (ticket["attempt"] == 1 and reason == "insufficient" and first_view
                    and job.get("repeat_uncertain") and not job.get("repeat_point_veto")
                    and job.get("phase") == "done" and not job.get("groups") and not job.get("cids")):
                follow = dict(ticket, attempt=2, until=now+2, deadline=now+PENDING_STEPS,
                              prior_footprint=first_view,
                              prior_hash=job["retained_pre_turn"]["digest"], dispatches=0)
                self._repeat_pending.append(follow)
                self._route_log(obs, "repeated_review_followup_pending", source_frame=newest.frame_id,
                                first_fresh_frame=frame, until=follow["until"])
        self._route_log(obs, "repeated_review_result", frames=[ticket["old"].frame_id, newest.frame_id],
                        requested_step=ticket["issued"], requested_action=ticket["action"],
                        executed=ticket["executed"], observed=frame is not None, fresh_frame=frame, reason=reason,
                        attempt=ticket["attempt"], extra_action=ticket["action"]!=ticket["native"],
                        measured_pose_area_fraction=first_view[0] if first_view else None)
        if frame is None:
            return super()._sample_frame(obs)

    def _process_queued_picks(self):
        result = super()._process_queued_picks()
        obs = self._last_observation
        if obs is None:
            return result
        self._repeat_state(obs)
        for fid, watch in list(self._repeat_waiting_native.items()):
            if int(obs.step_count) > watch["until"]:
                self._repeat_waiting_native.pop(fid)
                self._route_log(obs, "repeated_review_adjacent_released", frame=fid, reason="expired")
            elif watch["source"] is not None:
                self._repeat_adjacent(obs, fid, watch)
        return result

    def _repeat_adjacent(self, obs, fid, watch):
        """Yield to the completed native decision; reuse only a naturally improved frame."""
        now = int(obs.step_count)
        if now <= watch["step"] or now == watch.get("checked"):
            return
        watch["checked"] = now
        ticket, source, cid = watch["ticket"], watch["source"], watch["cid"]
        old, new = ticket["old"], ticket["new"]
        held = self._held.get(cid, {})
        bundle = self._capture_geometry.get(now)
        reason = None
        if (held.get("advice") != "REJECT" or held.get("fid") != fid
                or self._cue_known.get((fid, watch["mid"])) != cid
                or cid in self.instance_store._candidate_to_observation
                or self._proposal_queue.get(cid, {}).get("frame_id") != fid):
            reason = "native_candidate_owns_view"
        elif (getattr(self, "_area_cut", -1) != new.scope
                or self._repeat_closed(ticket, False) or source.get("status") not in OPEN
                or source.get("frame") != fid or source.get("raw_hash") != watch["digest"]
                or not source.get("orig") or sha256(source["orig"]).hexdigest() != watch["digest"]
                or self._linked_instance(source) is not None or self._retire(obs, source, "repeated_review")
                or source.get("queue_group") in self._review_closed or self._review_budget(source)["closed"]):
            reason = "source_settled"
        elif (not motion_available(self, obs) or self._repeat_active or getattr(self, "_va_job", None)
                or self._dispatch_jobs or self._cue_frames.get(fid, {}).get("phase") != "done"
                or any(j.get("phase") in ("pick", "evidence") for j in self._cue_frames.values())):
            return
        if reason is None:
            alternate = watch.get("sighting")
            if alternate is None:
                capture = self._bind_source_bundle(source)
                alternate = make_sighting(capture, frame_id=fid, xy=source["xy"], box=source["box"],
                                          scope=new.scope, raw_hash=watch["digest"])
                if not same_region(new, alternate) or not _same_surface(old, alternate):
                    reason = "alternate_region_unbound"
                else:
                    watch["sighting"] = alternate
                    self._route_log(obs, "repeated_review_native_adjacent", frame=fid, cid=cid,
                                    rejected_mask=watch["mid"], source_box=source["box"],
                                    original_frames=[old.frame_id, new.frame_id])
        if reason is not None:
            self._repeat_waiting_native.pop(fid)
            self._route_log(obs, "repeated_review_adjacent_released", frame=fid, cid=cid, reason=reason)
            return
        if _visible(alternate.point, bundle) is None or _visible(new.point, bundle) is None:
            return
        prior = footprint(alternate, alternate.pose, alternate.hfov)
        current = footprint(alternate, bundle.measured_pose, bundle.hfov)
        if not _larger(prior, current):
            return
        follow = dict(ticket, attempt=2, adjacent_source=source, adjacent_sighting=alternate,
                      prior_hash=watch["digest"])
        frame, result = self._repeat_handoff(obs, follow)
        if frame is None and now < watch["until"]:
            return
        self._repeat_waiting_native.pop(fid)
        self._route_log(obs, "repeated_review_result", frames=[old.frame_id, new.frame_id],
                        earlier_fresh_frame=fid, rejected_cid=cid, rejected_mask=watch["mid"],
                        requested_step=None, requested_action=None, actual_route_action=obs.previous_action,
                        extra_action=False, attempt=2, executed=False, observed=frame is not None,
                        fresh_frame=frame, reason=result, capture="improved_native_route_frame",
                        previous_area_fraction=prior[0], measured_pose_area_fraction=current[0])

    def _repeat_handoff(self, obs, ticket):
        from cue_queue_agent import thumbnail

        item = self._remember_route_image(obs, {})
        info = self._last_feed_info or {}
        fid = info.get("frame_id") if info.get("is_keyframe") else None
        if type(fid) is not int:
            fid = self._tool_capture_frame().get("frame_id")
        if type(fid) is not int or fid in self._cue_frames:
            return None, "fresh_frame_unavailable"
        item["ids"] = (fid,)
        row = self._attach_exact_route_frame(item, {s.frame_id for s in (ticket["old"], ticket["new"])})
        if row is None or row["digest"] in {ticket["old"].raw_hash, ticket["new"].raw_hash, ticket.get("prior_hash")}:
            return None, "fresh_rgb_unavailable"
        # PreserveRelookEvidence attaches the exact earlier RGB, reuses the
        # current SAM menu/point fallback and submits only accepted native picks.
        reference = ticket.get("adjacent_source", ticket["sources"][1])
        previous_detail = self._repeat_detail
        if "adjacent_sighting" in ticket:
            sight = ticket["adjacent_sighting"]
            bundle = self._capture_geometry[int(obs.step_count)]
            crop = detail_crop(row.get("raw"), sight, bundle)
            if crop is not None:
                self._repeat_detail = dict(fid=fid, digest=row["digest"], reference=reference["orig"],
                                           image=crop[0], box=crop[1])
                corners = _projected_corners(sight, bundle.measured_pose, bundle.hfov)
                points = [project(s.point, bundle.measured_pose, bundle.hfov)
                          for s in (sight,ticket["old"],ticket["new"])]
                if corners is not None and all(p is not None for p in points) and hasattr(self, "client"):
                    projected = [np.round(1000*p[0],4).tolist() for p in points]
                    box = np.round(1000*np.r_[corners.min(axis=0),corners.max(axis=0)],4).tolist()
                    self._repeat_detail.update(source_frame=reference["frame"], sighting=sight, bundle=bundle,
                        projected=dict(xy=projected[0], box=box, witnesses=projected[1:]))
        self._repeat_handling = True
        try:
            accepted = self._handoff_retained_frame(obs, reference, row)
        finally:
            self._repeat_handling = False
            self._repeat_detail = previous_detail
        self._cue_last_sample = int(obs.step_count)
        self._cue_recent.append(thumbnail(obs.rgb))
        saved = self._cue_frames.get(fid, {})
        outcome = saved.get("retained_pre_turn", {}).get("motion_review", (None, None))[0]
        if accepted:
            return fid, "submitted_for_native_review"
        if saved.get("phase") == "select":
            return fid, "awaiting_native_review"
        return fid, outcome or "no_matching_selection"


def install(agent):
    if not isinstance(agent, RepeatedReview):
        agent.__class__ = type("RepeatedReviewAgent", (RepeatedReview, type(agent)), {})
