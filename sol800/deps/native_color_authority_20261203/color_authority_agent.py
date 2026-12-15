"""Keep the visual model's requested-color decisions bound to the original SAM selection."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_bound_review_20261203"))
from bound_review_agent import BoundReviewAgent
from color_hold_agent import NativeColorHoldAgent, VLMDecisionClient, build_appearance_review


COLOR_POLICY = (
    "Judge the requested color from the original pixels of the selected object in context. "
    "Judge the color independently for the actual instruction. If illumination prevents a reliable "
    "judgment, use UNCERTAIN. Distinguish selected pixels from adjoining surfaces. "
    "An explicit color rejection of this selection requires fresh visual evidence to reconsider."
)
APPEARANCE_FIELDS = (
    "Return JSON with object_type (match/other/uncertain), ownership (selected/adjacent_only/uncertain), "
    "category_evidence (diagnostic/insufficient), visual_cue (visible identifying feature), "
    "color_requested (boolean), color_relation (match/compatible_shade/incompatible/uncertain/unconstrained), "
    "other_attributes (supported/contradicted/uncertain/none), verdict (ACCEPT/REJECT/UNCERTAIN), and reason."
)


class ColorAuthorityAgent(BoundReviewAgent):
    def _init_cues(self):
        super()._init_cues()
        if getattr(self, "_authority_session", None) is not self._proposal_queue:
            self._authority_session = self._proposal_queue
            self._source_rejections = {}

    def _source_key(self, obs, cid):
        row = self._proposal_queue.get(cid)
        if not row or obs is None:
            return None
        task = (str(obs.episode_id), obs.goal_text, row.get("goal_index"))
        src = self._surface.get(cid, {})
        if (src.get("fid") == row.get("frame_id") and src.get("raw_hash")
                and isinstance(src.get("mask"), np.ndarray) and src["mask"].dtype == bool):
            mask = src["mask"]
            return (*task, src["raw_hash"], mask.shape, sha256(mask.tobytes()).hexdigest())
        return (*task, cid, row.get("frame_id"), tuple(row.get("bbox") or ()))

    def _appearance(self, obs, job, images):
        cid = job["cids"][0]
        row = self._proposal_queue[cid]
        raw = job["rgb"]
        src = self._surface.get(cid, {})
        bound = (src.get("fid") == row.get("frame_id") == job["fid"] and src.get("pair")
                 and src.get("raw_hash") == sha256(raw).hexdigest())
        locator = next((img for key,img in images if key == "shape_locator_grayscale"), None)
        prompt, attached, _ = build_appearance_review(raw, row["bbox"], job["goal"], cid,
                                                       row.get("goal_index"), locator)
        prompt = prompt.split('Return {"verdict"')[0] + " " + COLOR_POLICY
        if bound:
            attached = [*attached[:2], ("selected_left_complement_right", src["pair"])]
            prompt += (" In the last two-pane image, left shows only selected pixels. Right shows only "
                       "their surroundings. The gray fill carries no object or color information.")
        prompt += " " + APPEARANCE_FIELDS
        attached.extend((k,v) for k,v in images if k.startswith("goal_image_"))
        if len(VLMDecisionClient._image_parts(attached)) != len(attached):
            return None
        answer = NativeColorHoldAgent._chat(self, obs, job, "native_cue_appearance", prompt, attached)
        if not isinstance(answer, dict) or answer.get("verdict") not in ("ACCEPT","REJECT","UNCERTAIN"):
            return answer
        raw_verdict = answer["verdict"]
        verdict = raw_verdict
        reason = answer.get("reason") or ""
        if raw_verdict == "REJECT" and answer.get("color_requested") is True and answer.get("color_relation") == "incompatible":
            key = self._source_key(obs, cid)
            self._source_rejections[key] = reason or "GPT rejected the requested color on this selection."
        elif raw_verdict == "ACCEPT":
            if answer.get("object_type") == "other" or answer.get("ownership") == "adjacent_only" or answer.get("other_attributes") == "contradicted":
                verdict = "REJECT"
            elif not (bound and answer.get("object_type") == "match" and answer.get("ownership") == "selected"
                      and answer.get("category_evidence") == "diagnostic" and str(answer.get("visual_cue") or "").strip()
                      and answer.get("other_attributes") in ("supported","none")
                      and ((answer.get("color_requested") is False and answer.get("color_relation") == "unconstrained")
                           or (answer.get("color_requested") is True and answer.get("color_relation") in ("match","compatible_shade")))):
                verdict = "UNCERTAIN"
        rejection = self._source_rejections.get(self._source_key(obs, cid))
        if rejection:
            verdict, reason = "REJECT", rejection
        self._note(obs, "surface_verdict", job, cid=cid, mask_id=src.get("mid"), raw=raw_verdict,
                   effective=verdict, color_relation=answer.get("color_relation"), ownership=answer.get("ownership"),
                   category_evidence=answer.get("category_evidence"), source_color_veto=bool(rejection),
                   evidence_hashes={k:sha256(v).hexdigest() for k,v in attached})
        return dict(answer, verdict=verdict, reason=reason)

    def _chat(self, obs, job, kind, prompt, images):
        if kind == "native_cue_appearance":
            return self._appearance(obs, job, images)
        if kind == "native_pending_review":
            cid = job["cid"]
            key = self._source_key(obs, cid)
            rejection = self._source_rejections.get(key)
            if rejection:
                self._completed_bound_ids.add(cid)
                self._route_log(obs, "authority_bound_reject", cid=cid, source_frame=job["fid"], stage="independent")
                return {"tool_call":{"name":"commit_candidates","reviews":[dict(candidate_id=cid, verdict="REJECT", reason=rejection)]}}
            # The parent checks native object ownership and the diagnostic pixel. No calibrated
            # family is installed; its uncalibrated branch preserves independent color rejection.
            result = super()._chat(obs, job, kind, prompt, images)
            reviews = (result or {}).get("tool_call", {}).get("reviews", [])
            if reviews and reviews[0].get("verdict") == "REJECT":
                self._source_rejections[key] = reviews[0]["reason"]
            return result
        return super()._chat(obs, job, kind, prompt, images)

    def _tool_commit_candidates(self, reviews, label=""):
        self._init_cues()
        if not isinstance(reviews, (list, tuple)):
            return super()._tool_commit_candidates(reviews, label)
        guarded = []
        for row in reviews:
            cid = row.get("candidate_id") if isinstance(row, dict) else None
            key = self._source_key(self._last_observation, cid) if cid else None
            if (key is not None and self._proposal_queue[cid].get("status") == "pending"
                    and str(row.get("verdict", "")).upper() == "REJECT"):
                # The official tool has just a verdict and free-text reason. Honor an explicit
                # rejection without attempting to infer the meaning of a color word in prose.
                self._source_rejections.setdefault(key, str(row.get("reason") or "Rejected by the native reviewer."))
            rejection = self._source_rejections.get(key)
            if rejection and row.get("verdict") != "REJECT":
                self._route_log(self._last_observation, "authority_bound_reject", cid=cid, stage="commit", proposed=row.get("verdict"))
                row = dict(row, verdict="REJECT", reason=rejection)
            guarded.append(row)
        return super()._tool_commit_candidates(guarded, label)

    def _build_decider_input(self, observation, local_map=False):
        state, raster = super()._build_decider_input(observation, local_map)
        state = dict(state)
        for key in ("surface_evidence_policy","appearance_review_policy","calibrated_color_candidates"):
            state.pop(key, None)
        state["source_color_review_policy"] = COLOR_POLICY
        return state, raster

    def _decider_next(self, observation, event, images=None, state_fn=None):
        def with_policy():
            value = state_fn()
            if isinstance(value, tuple):
                return dict(value[0], source_color_review_policy=COLOR_POLICY), value[1]
            return dict(value, source_color_review_policy=COLOR_POLICY)
        # Bypass only the two obsolete prompt decorators. The native route/decision loop is inherited here.
        return NativeColorHoldAgent._decider_next(self, observation, event, images=images,
                                                  state_fn=with_policy if state_fn is not None else None)
