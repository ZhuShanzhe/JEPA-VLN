"""Predict visibility for map-verified return cameras with the existing JEPA head."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"instance_view_prediction_20261202"))
from instance_view_worker import Worker, framing

with np.load(sys.argv[1], allow_pickle=False) as packet:
    past = packet["source"]
    source_box = packet["box"]
    worker = Worker()
    feature = worker.feature(packet["crop"])
    pred = worker.predictor.predict_batch(feature,source_box,past,packet["views"],packet["yaw"],packet["focal"])
    scores = framing(pred["boxes"])
    scores = np.where(pred["valid"],scores,-1.)
    print("REVISIT_VIEWS "+json.dumps(dict(scores=scores.tolist(),boxes=pred["boxes"].tolist())))
