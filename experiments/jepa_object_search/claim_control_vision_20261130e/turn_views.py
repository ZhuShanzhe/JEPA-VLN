"""One physical left turn at every flagged original report opportunity, no controller or API calls."""
import hashlib
import json
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment,_env_action
from habitat.config import read_write

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def render(p,events):
    payload=json.loads(p.read_bytes()); ep,=payload["episodes"];opts=payload["manifest"]["arguments"]
    eid=ep["episode_id"];house=eid.split("_ep")[0]
    folder=HERE/"private_turn"/p.parent.name;folder.mkdir(parents=True,exist_ok=True)
    scene=Path(opts["dataset_dir"])/house
    data=run_eval.load_custom_dataset(*(str(scene/(k+".json")) for k in ("episodes","queries","goals")),goal_type=opts["goal_type"])
    item,=[e for e in data if e.episode_id==eid];data.episodes=[item]
    cfg=run_eval.load_habitat_config(opts["config"]);run_eval.configure_hm3d_scene_root(cfg,Path(opts["scene_root"]))
    run_eval.attach_resolved_scene_paths(data,Path(opts["scene_root"]))
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.scene=item.scene_id;cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg)
    try:
        obs=_reset_environment(env,item,data)
        rows=ep["paper"]["steps"]
        for row in rows:
            t=int(row["step"])
            if t in events:
                assert row["action"]==6
                pos=env.sim.get_agent_state().position.copy()
                assert np.linalg.norm(pos-row["position_before"])<.002
                if row["steps_remaining"]>=2:
                    turned=env.step(_env_action(2))["rgb"][...,:3]
                    assert np.linalg.norm(env.sim.get_agent_state().position-pos)<1e-4
                    square=cv2.resize(turned,(518,518),interpolation=cv2.INTER_AREA)
                    assert cv2.imwrite(str(folder/f"{t}.png"),cv2.cvtColor(square,cv2.COLOR_RGB2BGR))
                    env.step(_env_action(3))  # restore to keep the next frozen report pose untouched
            if t>=max(events):break
            if 1<=row["action"]<=5:obs=env.step(_env_action(row["action"]))
    finally:env.close()


if __name__=="__main__":
    os.umask(0o077);cv2.setNumThreads(1)
    cases=[c for n in ("heldout","dev","controls") for c in json.loads((HERE/("private_"+n+".json")).read_bytes())]
    jobs=[(c["run"],{r["step"] for r in c["rows"] if r["decision"]=="reobserve"}) for c in cases]
    jobs=[(r,s) for r,s in jobs if s]
    for r,s in jobs[int(sys.argv[1])::int(sys.argv[2])]:
        render(ROOT/"mapping_runtime/runs"/r/"result.json",s)
        print(r,len(s),flush=True)
