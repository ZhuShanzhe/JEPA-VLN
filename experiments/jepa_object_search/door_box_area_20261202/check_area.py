"""Exercise both cap paths and the constraints shared by the two policies."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "door_disambiguation_20261202"))
from door_pair import compatible_masks
from door_perception import make_candidates


if __name__ == "__main__":
    wide = dict(mask_id=1, centroid=[750, 500], bbox=[500, 0, 1000, 1000])
    frame = np.array([0, 0, 518, 518])
    narrow = np.array([85, 215, 291, 420])
    assert not compatible_masks([wide], frame)
    assert 1 in compatible_masks([wide], frame, max_box_area=None)
    assert not compatible_masks([wide], narrow, max_box_area=None)

    box = [262, 0, 518, 518]
    candidate = dict(frame_id=46, refined=True, candidate_id="synthetic", bbox=box)
    client = SimpleNamespace(prepare_pixels=lambda *a, **k: {"candidates": [candidate]})
    choices = [dict(mask_id=None, seed=np.array([600, 500]), white="yes")]
    assert not make_candidates(client, 46, choices)[0]
    assert len(make_candidates(client, 46, choices, max_box_area=None)[0]) == 1
    candidate["frame_id"] = 45
    assert not make_candidates(client, 46, choices, max_box_area=None)[0]
    print("passed: wide boxes enabled; ROI and same-frame checks still apply")
