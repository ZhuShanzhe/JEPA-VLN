"""Select Mesa's unindexed software EGL device for the legacy Habitat replay process."""
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
from habitat.config import read_write
from evaluation.main import run_eval

HERE=Path(__file__).resolve().parent
assert os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1" and os.environ["CUDA_VISIBLE_DEVICES"]==""
read_config=run_eval.load_habitat_config


def cpu_config(*args,**kwargs):
    cfg=read_config(*args,**kwargs)
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    return cfg


if __name__=="__main__":
    script="check_fresh_replay.py" if sys.argv[1:]==["--calibrate"] else "replay.py"
    with patch.object(run_eval,"load_habitat_config",cpu_config):
        runpy.run_path(str(HERE/script),run_name="__main__")
