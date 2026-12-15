"""Two research arms with one common claim ledger and a single viewpoint-policy switch."""
import json
from io import BytesIO
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / name) for name in (
    "verify_pose_transfer_20261130c", "claim_control_identity_20261130e",
    "claim_control_vision_20261130e",
)]
from trace_agent import TracedOpeningAndVerificationAgent
from cross_view import CrossViewClaimGate
from consensus import ConsensusVision

REVIEW_MESSAGE = ("The local visual checks did not identify the requested object in either the "
                  "registered crop or the current observation. Inspect the candidate and current "
                  "view independently. Report if justified; otherwise reobserve, approach, or explore.")


class ReportChecks:
    """Extend the existing pre-report checks at the native dispatch boundary."""

    def __init__(self, native, agent):
        self.native = native
        self.agent = agent
        self.cross_view = CrossViewClaimGate()

    def note_action(self, action):
        self.native.note_action(action)

    def assess(self, candidate):
        obs, node = self.agent._claim_context
        decision = self.native.assess(candidate)
        if decision["decision"] in ("duplicate", "reobserve"):
            return decision
        identity = self.cross_view.assess(self.agent, obs, node)
        result = identity
        if result["decision"] not in ("allow", "reobserve"):
            raise ValueError("Unexpected pre-report decision")
        folder = getattr(self.agent, "output_dir", None)
        if folder:
            row = dict(step=int(obs.step_count), iid=node.iid,
                       cross_view=identity["reason"],
                       result=result["decision"])
            with (Path(folder) / "shared_claim_checks.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        return result

    def record_sent(self, candidate):
        obs, node = self.agent._claim_context
        self.native.record_sent(candidate)
        self.cross_view.record_sent(self.agent, obs, node)


class SharedClaimAgent(TracedOpeningAndVerificationAgent):
    """The JEPA arm. Native accounting runs only when an actual report is sent."""

    def _review_init(self):
        super()._review_init()
        # A new episode must start with empty identity and visual memories.
        prior = getattr(self, "_control_vision", None)
        if prior is not None:
            close = getattr(prior, "close", None)
            if close is not None:
                close()
        self._control_vision = ConsensusVision()
        self._rr_identity = ReportChecks(self._rr_identity, self)
        self._claim_hint_cache = {}

    def _arrival_hint(self, obs, node):
        """Evaluate the visual warning on the current frame, before the original high-level decision."""
        key = (int(obs.step_count),node.iid,tuple(node.observation_ids))
        if key in self._claim_hint_cache:
            return self._claim_hint_cache[key]
        marker = (obs.episode_id,node.iid)
        self._control_vision.pending.discard(marker)
        self._control_vision.confirmed_absence.discard(marker)
        verdict = self._control_vision.evaluate(self, obs, node)
        hint = None
        image = None
        if verdict["reason"] == "independent_visual_absence_at_source_and_report":
            fid, = [r["frame"] for r in verdict["evidence"]["sources"]]
            record, = [self.instance_store.observations[k] for k in node.observation_ids
                       if k in self.instance_store.observations and self.instance_store.observations[k].frame_id==fid]
            hint = dict(iid=node.iid,source="registered crop and current RGB",message=REVIEW_MESSAGE)
            meta,raw = self.client.get_frame_image(fid)
            if meta.get("found") and raw:
                with Image.open(BytesIO(raw)) as src:
                    patch=src.convert("RGB").resize((518,518)).crop(tuple(record.bbox))
                    image=self.vlm.encode_rgb(np.asarray(patch))
        self._claim_hint_cache = {key:(hint,image)}
        return hint,image

    def _decider_next(self, observation, event, images=None, state_fn=None):
        node = self.instance_store.get(self.target_instance_id) if event=="arrival" else None
        if node is None or node.reported:
            return super()._decider_next(observation,event,images,state_fn)
        try:
            hint, crop = self._arrival_hint(observation,node)
        except (OSError,RuntimeError,ValueError,TimeoutError,EOFError) as exc:
            self._log_event("claim evidence unavailable: "+type(exc).__name__)
            hint,crop=None,None
        self._branch_event(observation,"arrival_visual_warning",iid=node.iid,present=bool(hint))
        if not hint:
            return super()._decider_next(observation,event,images,state_fn)
        original = state_fn or (lambda:self._build_decider_input(observation))
        sources = tuple(node.observation_ids)
        def with_hint():
            state, view = original()
            # A tool invoked by the native decider can update the active target or its source.
            if (self.target_instance_id!=node.iid or self.instance_store.get(node.iid) is not node
                    or node.reported or tuple(node.observation_ids)!=sources):
                return state,view
            return dict(state,visual_claim_review=hint),view
        payload = list(images or [])
        if crop is not None:
            # At the native image cap the client keeps core images and the newest extras.
            # Give every original image (including images returned by tools) priority.
            after_current = int(bool(payload) and payload[0][0] == "current_observation")
            payload.insert(after_current,("registered_candidate_crop",crop))
        return super()._decider_next(observation,event,payload,with_hint)

    def _review(self, node, obs):
        self._claim_context = (obs, node)
        try:
            return super()._review(node, obs)
        finally:
            self._claim_context = None


class MatchedTurnAgent(SharedClaimAgent):
    """Identical stack, including exploration and approach. Use the existing turn fallback for review."""

    def _verification_view_action(self, obs, node):
        self._branch_event(obs, "matched_turn_fallback", action=2)
        return None
