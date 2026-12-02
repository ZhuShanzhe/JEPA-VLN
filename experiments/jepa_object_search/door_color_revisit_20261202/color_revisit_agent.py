"""Reobserve a conflicted white-door identity using a synchronized map frame."""
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "door_jepa_closed_loop_20261202"))
from jepa_door_agent import JepaDoorAgent, changed_view, measure, read_source, sensor_bridge
from frame_binding import exact_stride_alignment, native_packet, same_live_rgb, snapshot_at, vggt_rgb


class ColorRevisitAgent(JepaDoorAgent):
    def _review_init(self):
        super()._review_init()
        self._pending_door_color = None
        self._door_capture = None

    def _frame_alignment(self, snapshot, rgb):
        captured = self._door_capture
        if captured and captured[1] is not None and captured[1][1] is snapshot:
            return exact_stride_alignment(snapshot, rgb, 6)
        return super()._frame_alignment(snapshot, rgb)

    def _revision_is_current(self, revision):
        state = self.client.get_state()
        return all(state.get(key) == revision.get(key) for key in ("num_frames", "num_submaps", "num_loop_closures"))

    def _fresh_view(self, obs):
        """Bind one live observation to the same native frame and map revision as its mask."""
        step = int(obs.step_count)
        previous = self._door_capture
        if previous is not None and previous[0] == step:
            return previous[1]
        self._door_capture = (step, None)
        if self._last_observation is not obs:
            return None
        grid = vggt_rgb(obs.rgb)
        feed = (self._last_feed_info or {}).get("frame_id")
        if feed is not None and self._last_frontier_step == step:
            result, reason = self._bind_frame(int(feed), grid, step)
            if result is not None:
                self._door_capture = (step, result)
                self._door_event(obs, "door_sync_ready", method="native_feed")
                return result
        fresh = self._tool_capture_frame().get("frame_id")
        if fresh is None:
            reason = "capture_not_available"
        else:
            self.client.flush_map()
            if self.client.wait_idle(timeout=12., poll=.2):
                self._plan_exploration(obs, select=False)
                result, reason = self._bind_frame(int(fresh), grid, step)
                if result is not None:
                    self._door_capture = (step, result)
                    self._door_event(obs, "door_sync_ready", method="fresh_native_capture")
                    return result
            else:
                reason = "mapper_busy_after_capture"
        self._door_event(obs, "door_sync_wait", reason=reason)
        return None

    def _bind_frame(self, fid, grid, step):
        revision = self._frontier_server_revision
        if self._last_frontier_step != step or not isinstance(revision, dict):
            return None, "map_revision_unavailable"
        snapshot = snapshot_at(self.client, fid, revision)
        if snapshot is None:
            return None, "capture_not_in_current_map"
        rgb = read_source(self.client, fid)
        if rgb is None or not same_live_rgb(rgb, grid):
            return None, "keyframe_does_not_match_live_rgb"
        packet = native_packet(sensor_bridge, snapshot, rgb, self._frontier_scale, self.align_R, revision, fid, step)
        if packet is None:
            return None, "current_rgb_or_depth_unaligned"
        return (packet, snapshot, rgb), "ok"

    def _match_remembered_white(self, obs, group, source, rows, pose, scale):
        if self._pending_door_color is not None:
            return []
        group.distinct_pair_seen |= len(rows) == 2
        self._jepa_pose[source.frame] = pose
        matches = {}
        conflicts = []
        if rows and group.distinct_pair_seen and source.frame not in group.memory:
            for old, previous_pose, eligible in list(group.memory.values())[-4:]:
                if not changed_view(previous_pose, pose, scale):
                    continue
                previous, _ = measure(self.client, [r for r in old.candidates if r["native"]["candidate_id"] in eligible], scale)
                if not previous:
                    continue
                for i, j, score, gap in self._match_frame(
                        obs, old, previous, previous_pose, source, rows, pose, scale, identity_only=True):
                    first, latest = previous[i], rows[j]
                    colors = {first["white"], latest["white"]}
                    if colors == {"yes", "no"}:
                        conflicts.append((score, old, first, previous_pose, source, latest, pose))
                    elif "yes" in colors and "no" not in colors:
                        matches[j] = gap
        if rows:
            group.memory[source.frame] = (source, pose, {r["native"]["candidate_id"] for r in rows})
        if conflicts and self._pending_door_color is None:
            score, old, first, old_pose, live, latest, live_pose = max(conflicts, key=lambda item: item[0])
            self._pending_door_color = SimpleNamespace(
                references=((old, first, old_pose), (live, latest, live_pose)), start=int(obs.step_count),
                group=group, checked=set(), last_check=-1, scans=0)
            group.plan = None
            self._door_event(obs, "door_color_conflict_saved", score=round(score, 4),
                             reference_action=old.step+1, current_action=live.step+1)
            # Keep this episode in evidence collection until the conflicted identity is resolved.
            return []
        if matches:
            self._door_event(obs, "door_cross_view_matched", errors_m=list(matches.values()),
                             verified_white=len(matches), provisional_white=0, matched=len(matches),
                             method="frozen_heading_jepa")
        return [rows[j] for j in sorted(matches)]

    def _next_view(self, obs, group, packet, source, rows, height):
        pending = self._pending_door_color
        if pending is not None:
            source, anchor, _ = pending.references[-1]
            fresh, _ = measure(self.client, [anchor], packet["scale"])
            if fresh:
                rows = fresh
            else:
                return None
        return super()._next_view(obs, group, packet, source, rows, height)

    def _clear_review(self):
        self._pending_door_color = None
        self._door = None

    def _advance(self, obs):
        pending = self._pending_door_color
        if pending is None:
            return super()._advance(obs)
        step = int(obs.step_count)
        group = pending.group
        if step - group.start > 26:
            self._door_event(obs, "door_color_review_expired", views=len(pending.checked))
            self._clear_review()
            self._door_cooldown = step + 12
            return None
        current = self._fresh_view(obs)
        if current is None:
            # A stationary scan can get a usable live pose without driving on stale geometry.
            if pending.scans < 2 and not self._last_motion_failed:
                pending.scans += 1
                action = 3 if obs.previous_action == 2 else 2
                self._door_event(obs, "door_color_localization_scan", action=action)
                return action
            return None
        packet, snapshot, rgb = current
        pending.scans = 0
        candidate = None
        ready_for_review = step > pending.start and packet["frame_id"] not in pending.checked and (
            changed_view(pending.references[-1][2], packet["map_pose"], packet["scale"])) and (
            len(pending.checked) < 4 and step - pending.last_check >= 2)
        if ready_for_review:
            pending.last_check = step
            pending.checked.add(packet["frame_id"])
            candidate = self._review_frame(obs, packet, snapshot, rgb, pending.references)
        if candidate is not None:
            source, row, pose, color = candidate
            self._door_event(obs, "door_color_rechecked", verdict=color, source_action=source.step+1,
                             depth_points=row["count"], depth_spread_m=round(row["spread"], 3))
            if color == "yes":
                self._jepa_pose[source.frame] = pose
                self._pending_door_color = None
                return self._handoff(obs, source, [dict(row, white="yes")])
            if color == "no":
                self._clear_review()
                self._door_cooldown = step+8
                return None
        return self._next_view(obs, group, packet, None, [], packet["camera_height"])

    def _review_frame(self, obs, packet, snapshot, rgb, references):
        rev = packet["map_revision"]
        if not self._revision_is_current(rev):
            return None
        hints = []
        for old, ref, pose in references:
            rows, _ = measure(self.client, [ref], packet["scale"])
            if rows:
                hints.append((old, rows[0], pose))
        if not hints:
            return None
        source = SimpleNamespace(frame=packet["frame_id"], step=int(obs.step_count), rgb=rgb,
                                 selections=None, candidates=None, earlier_rows=[v[1] for v in hints],
                                 earlier_rgb=None, roi=np.array([38, 52, 480, 476]))
        measured = self._metric_frame(obs, source, packet, {source.frame: snapshot})
        if measured is None or not measured[0] or not self._revision_is_current(rev):
            self._door_event(obs, "door_color_review_hold", reason="no_synchronized_mask_depth")
            return None
        rows, pose, _ = measured
        matches = {j for old, ref, old_pose in hints for _, j, _, _ in self._match_frame(
            obs, old, [ref], old_pose, source, rows, pose, packet["scale"], identity_only=True)}
        if len(matches) != 1:
            self._door_event(obs, "door_color_review_hold", reason="identity_missing_or_ambiguous")
            return None
        row = rows[matches.pop()]
        color = self._review_current_color(obs, rgb, row)
        if not self._revision_is_current(rev):
            self._door_event(obs, "door_color_review_hold", reason="map_changed_during_review")
            return None
        return source, row, pose, color

    def _review_current_color(self, obs, rgb, row):
        l, t, r, b = np.clip(row["native"]["bbox"], 0, 518).astype(int)
        if min(r-l, b-t) < 36 or (r-l)*(b-t) < .012*518**2:
            return "uncertain"
        crop = rgb[t:b, l:r]
        context = rgb.copy()
        cv2.rectangle(context, (l, t), (r, b), (255, 100, 0), 2)
        self.vlm.set_trace_context(episode=str(obs.episode_id), step=int(obs.step_count), goal_text=obs.goal_text)
        answer = self.vlm.chat_json(
            "Review the selected, depth-supported door leaf marked by the rectangle in the current view. "
            "Use the separate unaltered crop to judge the door leaf itself, especially its large central surface. "
            "Ignore surrounding walls, trim, neighboring leaves and bright reflections. Consider cast shadow. "
            "Return yes only for a clearly white actual door leaf. For an obstructed, tiny or ambiguously lit "
            'leaf return uncertain. For a clearly different color or non-door return no. Return {"white":"yes|no|uncertain"}.',
            images=[("current_view", self.vlm.encode_rgb(context)), ("unaltered_leaf_crop", self.vlm.encode_rgb(crop))],
            trace_kind="door_aligned_color_review")
        color = answer.get("white") if isinstance(answer, dict) else None
        return color if color in ("yes", "no") else "uncertain"

    def _verify_current(self, obs, node, old, ref, old_pose):
        current = self._fresh_view(obs)
        if current is None:
            return False, "current_exact_mapped_frame_unavailable"
        packet, snapshot, rgb = current
        if (ref["white"] == "yes" and packet["frame_id"] == old.frame
                and self._revision_is_current(packet["map_revision"])):
            # This is the exact live, synchronized frame that was already reviewed.
            return True, "same_registered_rgb_view"
        review = self._review_frame(obs, packet, snapshot, rgb, ((old, ref, old_pose),))
        return (True, "frozen_jepa_live_same_door") if review is not None and review[3] == "yes" else (
            False, "frozen_jepa_live_color_or_identity_unconfirmed")
