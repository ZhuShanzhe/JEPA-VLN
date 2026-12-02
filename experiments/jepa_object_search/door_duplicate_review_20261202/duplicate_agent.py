"""Close native duplicate reviews initiated by automatic door registration."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "door_color_revisit_20261202"))
from color_revisit_agent import ColorRevisitAgent
from conflict_replay import ArchivedConflictAgent


def verdict_for(reply, neighbors, complete):
    if not isinstance(reply, dict):
        return None
    verdict = reply.get("decision")
    target = reply.get("duplicate_of")
    if verdict == "DUPLICATE" and type(target) is int and target in neighbors:
        return verdict, target
    if verdict == "NEW" and complete and target is None:
        return verdict, None
    return None


class DuplicateReviewAgent(ColorRevisitAgent):
    def _review_init(self):
        super()._review_init()
        self._door_reviews = {}

    def _door_commit_receipt(self, obs, source, rows, receipt):
        registered = list(super()._door_commit_receipt(obs, source, rows, receipt))
        by_candidate = {row["native"]["candidate_id"]: row for row in rows}
        images = dict(receipt.get("_tool_images", ()))

        for item in receipt.get("duplicate_review", ()):
            oid = item["observation_id"]
            record = self.instance_store.get_observation(oid)
            if record is None or record.candidate_id not in by_candidate or oid not in self._dup_ledger:
                continue
            entry = SimpleNamespace(source=source, row=by_candidate[record.candidate_id], images=images, tried=None,
                                    attempts=0)
            self._door_reviews[oid] = entry
            self._door_event(obs, "door_duplicate_queued",
                             neighbors=len(self._dup_ledger[oid]["neighbors"]))
            result = self._adjudicate_door_duplicate(obs, oid, entry)
            if result is not None and not result["reported"]:
                registered.append(result)
        return registered

    def _marked_instance(self, iid):
        node = self.instance_store.get(iid)
        if node is None:
            return None
        for oid in reversed(node.observation_ids):
            record = self.instance_store.get_observation(oid)
            if record is None or not record.candidate_id:
                continue
            try:
                meta, data = self.client.get_candidate_evidence(record.candidate_id, wide_only=True)
            except (OSError, RuntimeError):
                continue
            if meta.get("found") and data:
                return data
        # A bare frame is not enough to adjudicate which of two leaves was registered.
        return None

    def _adjudicate_door_duplicate(self, obs, oid, entry):
        pending = self._dup_ledger.get(oid)
        if pending is None or entry.attempts >= 2:
            return None
        current_label = f"dup_new_obs{oid}"
        current = entry.images.get(current_label)
        if not current:
            meta, current = self.client.get_candidate_evidence(entry.row["native"]["candidate_id"], wide_only=True)
            if not meta.get("found") or not current:
                self._door_event(obs, "door_duplicate_held", reason="new_mask_image_missing")
                return None
        images = [("candidate_door", current)]
        neighbors = []
        for ref in pending["neighbors"]:
            iid = ref["instance_id"]
            picture = self._marked_instance(iid)
            if picture:
                images.append((f"existing_door_{iid}", picture))
                neighbors.append(iid)
        complete = len(neighbors) == len(pending["neighbors"])
        signature = tuple(neighbors)
        if entry.tried == signature:
            return None
        if not neighbors:
            self._door_event(obs, "door_duplicate_held", reason="registered_mask_images_missing")
            return None
        entry.attempts += 1
        entry.tried = signature
        self.vlm.set_trace_context(episode=str(obs.episode_id), step=int(obs.step_count), goal_text=obs.goal_text)
        reply = self.vlm.chat_json(
            "Decide the physical identity of the highlighted door leaf in candidate_door. "
            "Each existing_door_N image highlights the stored observation for instance N. "
            "Compare where the marked leaf sits in the wall, its hinges, frame, threshold, and nearby fixtures. "
            "Two adjacent leaves of the same color can be distinct. Other leaves in any image are context, "
            "and the map distance is only a hint. Use DUPLICATE only if the new highlighted leaf is the same "
            "physical leaf as exactly one marked existing instance. Use NEW only if the leaf is clearly distinct "
            "from every neighbor and all comparison images are provided. Otherwise return UNCERTAIN. "
            f"Available instance IDs {json.dumps(neighbors)}. All neighbors pictured {str(complete).lower()}. "
            'Return {"decision":"DUPLICATE|NEW|UNCERTAIN","duplicate_of":integer or null}.',
            images=images, trace_kind="door_native_duplicate_review")
        verdict = verdict_for(reply, neighbors, complete)
        if verdict is None:
            self._door_event(obs, "door_duplicate_held", reason="visual_identity_inconclusive",
                             compared=len(neighbors), complete=complete)
            return None
        decision, target = verdict
        result = self._tool_resolve_duplicate(oid, decision, duplicate_of=target)
        return result if isinstance(result, dict) and result.get("resolved") else None

    def _tool_resolve_duplicate(self, observation_id, decision, duplicate_of=None, text=""):
        result = super()._tool_resolve_duplicate(observation_id, decision, duplicate_of=duplicate_of, text=text)
        if not isinstance(result, dict) or not result.get("resolved"):
            return result
        tracked = self._door_reviews.pop(result["observation_id"], None)
        if tracked is None:
            return result
        obs = self._last_observation
        iid = result["instance_id"]
        if not result["reported"]:
            self._door_confirmed[iid] = tracked.source.step
            self._jepa_reference[iid] = tracked.source, tracked.row, self._jepa_pose[tracked.source.frame]
        self._door_event(obs, "door_duplicate_resolved", verdict=result["resolved"],
                         previously_reported=bool(result["reported"]))
        return result

    def _advance(self, obs):
        # Evidence may become available after the mapper has processed a queued registration.
        for oid, entry in list(self._door_reviews.items()):
            if oid not in self._dup_ledger:
                self._door_reviews.pop(oid, None)
            elif int(obs.step_count) - entry.source.step <= 5 and self._adjudicate_door_duplicate(obs, oid, entry):
                return self._choose_high_level_target(obs, "world_state_updated")
        return super()._advance(obs)


class ArchivedDuplicateReviewAgent(DuplicateReviewAgent, ArchivedConflictAgent):
    """Exercise the synchronized color conflict before entering native duplicate review."""
