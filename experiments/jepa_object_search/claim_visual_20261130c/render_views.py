"""Replay official movements up to each report and branch into fixed, charged yaw actions."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_env_action
from habitat.config import read_write

HERE=Path(__file__).resolve().parent
RT=HERE.parent/"mapping_runtime"


def views(receipt,steps,out):
    r=json.loads(receipt.read_bytes())
    raw=Path(r["result"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==r["result_sha256"]
    doc=json.loads(raw);e,=doc["episodes"];args=doc["manifest"]["arguments"]
    scene=e["episode_id"].split("_ep")[0]
    d=Path(args["dataset_dir"])/scene
    data=run_eval.load_custom_dataset(*(str(d/(k+".json")) for k in ("episodes","queries","goals")),goal_type=args["goal_type"])
    item,=[x for x in data if x.episode_id==e["episode_id"]]
    data.episodes=[item]
    cfg=run_eval.load_habitat_config(args["config"])
    run_eval.configure_hm3d_scene_root(cfg,Path(args["scene_root"]))
    run_eval.attach_resolved_scene_paths(data,Path(args["scene_root"]))
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg)
    try:
        for t in steps:
            obs=_reset_environment(env,item,data)
            for row in e["paper"]["steps"][:t]:
                if 1<=row["action"]<=5:obs=env.step(_env_action(row["action"]))
            original=np.array(env.sim.get_agent_state().position)
            assert np.linalg.norm(original-e["paper"]["steps"][t]["position_before"])<.002
            here=out/f"{t:03d}";here.mkdir(parents=True,exist_ok=True)
            for yaw in range(12):
                rgb=np.ascontiguousarray(obs["rgb"][...,:3])
                Image.fromarray(rgb).resize((768,768),Image.Resampling.LANCZOS).save(here/f"yaw{yaw:02d}.jpg",quality=92)
                if yaw<11:obs=env.step(_env_action(2))
                assert np.linalg.norm(env.sim.get_agent_state().position-original)<1e-4
    finally:env.close()


if __name__=="__main__":
    os.umask(0o077)
    panel=json.loads((RT/"pilots/jepa_round1_five_20261120/panel.json").read_bytes())["rows"]
    row,=[r for r in panel if r["ordinal"]==1]
    views(Path(row["ref"]),[65,88],HERE/"private_views/native")
    views(RT/"pilots/most_live_revisit_20261129/comparison/accepted/second"/(row["episode_id"]+".json"),[70,93],HERE/"private_views/adapted")
