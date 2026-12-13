"""Runtime worker interface for the learned joint menu."""
import json
import sys

import numpy as np

from joint_pose import PosePredictor


with np.load(sys.argv[1],allow_pickle=False) as p:
    predictor=PosePredictor()
    (quality,boxes),_=predictor.evaluate(p['crop'],p['box'],p['source'],p['views'],p['yaw'],p['focal'],p['aux'])
    print('REVISIT_VIEWS '+json.dumps(dict(scores=quality.tolist(),boxes=boxes.tolist()),allow_nan=False))
