"""Offer the current tracked location to native SAM/Astra review as spatial evidence."""
from hashlib import sha256
import math


def add_advisory(prompt, point, masks):
    x, y = (round(100 * value / 517) for value in point)
    prefix = (f"Tracked revisit cue on this exact RGB frame: approximately {x}% from the left "
              f"and {y}% from the top. It comes from matching the originally inspected surface across "
              "consecutive camera views. The spatial cue may be imprecise. "
              "Inspect that location first, then use the original RGB and the numbered SAM masks "
              "to decide which segments actually delineate valid visual candidates. ")
    if masks:
        prefix += f"Existing SAM regions covering this local pixel neighborhood: {', '.join(map(str, masks))}. "
    prefix += ("Consider the whole image and the original request. Return the usual native selections, "
               "including no selection if the image and masks do not support a candidate.\n\n")
    return prefix + prompt


class TrackHintMixin:
    def _route_log(self, obs, event, **fields):
        if event == "continuous_surface_check":
            tracks = fields.get("tracks") or []
            if tracks and all(t.get("reason") == "ok" for t in tracks):
                latest = tracks[-1]
                point = latest.get("tracked_anchor")
                local = fields.get("map_checks") or {}
                if (point and len(point) == 2 and all(math.isfinite(v) and 2 <= v < 516 for v in point)
                        and latest.get("photo_p80", 256) <= 18
                        and local.get("front_fraction", 1.) <= .15):
                    meta = getattr(self, "_jepa_last_capture_metrics", {})
                    digest = meta.get("stationary_image")
                    if meta.get("captured_id") == fields.get("frame") and isinstance(digest, str):
                        self._latest_review_location = dict(
                            episode=str(obs.episode_id), frame=fields["frame"], digest=digest,
                            pixel=tuple(point), transitions=len(tracks), map_reason=fields.get("reason"))
        return super()._route_log(obs, event, **fields)

    def _queue_mapped_current(self, obs, job):
        success = super()._queue_mapped_current(obs, job)
        location = getattr(self, "_latest_review_location", {})
        if (success and location.get("episode") == str(obs.episode_id)
                and location.get("frame") == job["new_frame"] and location.get("digest") == job["new_hash"]):
            self._cue_frames[job["new_frame"]]["track_review_location"] = dict(location)
            self._route_log(obs, "track_review_location_bound", source_frame=job["fid"], frame=job["new_frame"],
                            pixel=location["pixel"], transitions=location["transitions"],
                            map_reason=location["map_reason"])
        return success

    def _chat(self, obs, job, kind, prompt, images):
        track = job.get("track_review_location")
        if kind != "native_cue_select" or not track or track["episode"] != str(obs.episode_id):
            return super()._chat(obs, job, kind, prompt, images)
        frame = job["fid"]
        image_by_name = dict(images)
        rgb = image_by_name.get("source_frame")
        if (track["frame"] != frame or not rgb or sha256(rgb).hexdigest() != track["digest"]
                or not image_by_name.get(f"som_{frame}")):
            return super()._chat(obs, job, kind, prompt, images)
        support, _ = self.client._request(dict(cmd="native_mask_support_at_track", episode=track["episode"],
                                    frame_id=frame, image_sha256=track["digest"], pixel=track["pixel"]))
        masks = []
        if support.get("found") and support.get("frame_id") == frame and support.get("image_sha256") == track["digest"]:
            # The candidates and image pair still come from the native SAM proposal.
            masks = [r["mask_id"] for r in support["support"]]
        guided_prompt = add_advisory(prompt, track["pixel"], masks)
        self._route_log(obs, "track_hint_native_request", frame_id=frame, pixel=track["pixel"],
                        visual_transitions=track["transitions"], native_local_support=masks,
                        rgb_sha256=track["digest"], overlay_sha256=sha256(image_by_name[f"som_{frame}"]).hexdigest())
        return super()._chat(obs, job, kind, guided_prompt, images)
