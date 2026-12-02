"""Repeat one archived color-disagreement response for matching visual inputs."""
from hashlib import sha1
import json
from pathlib import Path
from unittest.mock import patch

from color_revisit_agent import ColorRevisitAgent

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "door_jepa_closed_loop_20261202/trials/jepa_identity"


class ArchivedConflictAgent(ColorRevisitAgent):
    def _review_init(self):
        super()._review_init()
        receipt, = SOURCE.glob("*/accepted.json")
        run = json.loads(receipt.read_bytes())["run_id"]
        log = ROOT / "mapping_runtime/runs" / run / "agent/vlm_calls.jsonl"
        matches = [row for row in map(json.loads, log.read_bytes().splitlines())
                   if row["kind"] == "door_instance_split" and row["context"]["step"] == 175 and row["ok"]]
        self._conflict_call, = matches
        self._conflict_replayed = False

    def _advance(self, obs):
        if self._conflict_replayed or int(obs.step_count) != self._conflict_call["context"]["step"]:
            return super()._advance(obs)
        originals = {record["label"]: record["sha1"] for record in self._conflict_call["images"]}
        delegate = self.vlm.chat_json

        def matching_response(text, images=None, trace_kind="json", **kwargs):
            if trace_kind == "door_instance_split" and not self._conflict_replayed:
                observed = {label: sha1(payload).hexdigest() for label, payload in images}
                # Both the pictured door pair and its SAM numbering must match the archive.
                keys = ("sam_numbered_regions", "earlier_door_view")
                if all(observed.get(key) == originals[key] for key in keys):
                    self._conflict_replayed = True
                    self._door_event(obs, "door_archived_color_reply_used")
                    return self._conflict_call["parsed_output"]
                self._door_event(obs, "door_archived_color_reply_skipped", reason="image_digest_changed")
            return delegate(text, images=images, trace_kind=trace_kind, **kwargs)

        with patch.object(self.vlm, "chat_json", side_effect=matching_response):
            return super()._advance(obs)
