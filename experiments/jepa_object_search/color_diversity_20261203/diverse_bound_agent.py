"""The source-bound reviewer, using the separately trained color weights in this directory."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
FIRST=HERE.parent/'native_bound_review_20261203'
sys.path.insert(0,str(FIRST))
from bound_review_agent import BoundReviewAgent


@lru_cache(maxsize=1)
def _trained_head():
    spec=importlib.util.spec_from_file_location('native_diverse_learned_shade',FIRST/'learned_color_head.py')
    model=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    # This is a private module instance: the first model and its cached parameters remain addressable.
    model.MODEL_FILE=HERE/'color_head.json'
    model._load()
    return model


class DiverseBoundReviewAgent(BoundReviewAgent):
    @staticmethod
    def _color_model(raw,mask,measurement,requested_family):
        return _trained_head().adjudicate_color(raw,mask,measurement,requested_family=requested_family)
