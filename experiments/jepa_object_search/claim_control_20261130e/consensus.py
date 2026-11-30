"""Require an independent local visual check before acting on a weak detector disagreement."""
from io import BytesIO
from pathlib import Path
import sys

from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "claim_control_vision_20261130e"))
from visual_gate import ClaimControlVision, goal_category
from corroborate import Corroborator


class ConsensusVision(ClaimControlVision):
    def __init__(self):
        super().__init__()
        self.verifier = Corroborator()
        self.confirmed_absence = set()

    def close(self):
        super().close()
        self.verifier.close()

    def evaluate(self, agent, obs, node):
        if self.episode != obs.episode_id:
            self.confirmed_absence.clear()
        base = super().evaluate(agent, obs, node)
        marker = (obs.episode_id,node.iid)
        if base["decision"] == "allow":
            self.confirmed_absence.discard(marker)
            return base
        if marker in self.confirmed_absence:
            return {**base,"reason":"awaiting_bound_positive_evidence"}
        sources = base["evidence"]["sources"]
        answers = []
        if len(sources)==1 and obs.rgb is not None:
            fid = sources[0]["frame"]
            records = [agent.instance_store.observations[i] for i in node.observation_ids
                       if i in agent.instance_store.observations and agent.instance_store.observations[i].frame_id==fid]
            if len(records)==1:
                meta, raw = agent.client.get_frame_image(fid)
                if meta.get("found") and raw:
                    with Image.open(BytesIO(raw)) as source:
                        answers = self.verifier.assess(source, list(map(float,records[0].bbox)),
                            Image.fromarray(obs.rgb[...,:3]), goal_category(obs.goal_text))
        base["evidence"]["second_opinion"] = answers
        if answers==["ABSENT","ABSENT"]:
            self.confirmed_absence.add(marker)
            return {**base,"reason":"independent_visual_absence_at_source_and_report"}
        self.pending.discard(marker)
        return {**base,"decision":"allow","reason":"visual_warning_only"}
