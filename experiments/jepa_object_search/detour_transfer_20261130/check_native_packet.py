"""Validate target-blind inference on two archived native RGB/VGGT observations."""
import json
import math

import numpy as np
from inputs import HERE, ROOT, proposal_inputs
from planner import choose, request_prefix
from detour_ranker import DetourRanker
from layout_memory import LayoutMap
from long_data import FrozenImageEncoder
from prior_cues_score import visual_input


def main():
    history = ROOT / "most_live_revisit" / "private_preflight"
    with np.load(history / "source.npz") as src, np.load(history / "current.npz") as cur:
        x, y, heading = cur["map_pose"]
        sx, sy, previous_heading = src["map_pose"]
        dx, dy = (np.array([sx - x, sy - y]) * float(cur["scale"]))
        old = dict(x=math.sin(heading)*dx-math.cos(heading)*dy,
                   z=math.cos(heading)*dx+math.sin(heading)*dy,
                   yaw=previous_heading-heading, depth=src["depth"], episode="pair", floor=0)
        now = dict(x=0., z=0., yaw=0., depth=cur["depth"], episode="pair", floor=0)
        cells = LayoutMap.from_depth_history([old, now], episode="pair").cells
        visual = FrozenImageEncoder().encode([visual_input(cur["rgb"])])[0].astype(np.float32)
    ranker = DetourRanker()
    current, features, admitted = proposal_inputs(visual, cells)
    scores = ranker.score(current, features, mode="explore")
    assert np.isfinite(scores).all() and np.max(np.abs(current[24:])) == 0.
    selected = choose(ranker, visual, cells, 12)
    assert bool(admitted.any()) == (selected is not None)
    assert choose(ranker, visual, cells, 0) is None
    preview = request_prefix(ranker, visual, cells, 12)
    preview_action = None
    if preview:
        family, cursor = preview
        class Unobserved:
            def sweep(self, *pose):
                return {"state": "unknown"}
        preview_action = cursor.next_action(0,12,(0.,0.,0.),Unobserved(),0)
        assert preview_action in (None,2,3)
    assert request_prefix(ranker, visual, cells, 0) is None
    out = dict(proposals=len(scores), known_prefix=int(admitted.sum()),
               empty_budget_abstained=True, all_scores_finite=True,
               selected=selected[0] if selected else None, preview_action=preview_action,
               preview_family=preview[0] if preview else None, executed_actions=0)
    (HERE/"native_contract.json").write_text(json.dumps(out, indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    main()
