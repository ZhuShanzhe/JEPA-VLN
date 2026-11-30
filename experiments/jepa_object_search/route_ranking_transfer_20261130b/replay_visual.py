"""Recover the imagery for a post-hoc, privileged feature diagnostic on the frozen HM3D panel."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "detour_transfer_20261130"
sys.path.insert(0,str(SOURCE))
from render import simulator, use, ACTIONS
from routes import choices


def run(room):
    folder = SOURCE/"private"/str(room)
    spec = json.loads((folder/"provenance.json").read_text())
    with np.load(folder/"routes.npz") as archived:
        rgb = archived["rgb"]
        truth = archived["result"]
    scene, = Path(os.environ["SCENE_ROOT"]).glob("*/"+spec["scene"])
    sim = simulator(scene)
    sim.pathfinder.seed(spec["seed"])
    rng = np.random.default_rng(spec["seed"])
    views = []
    try:
        for _ in range(spec["attempts"]):
            if len(views) == len(rgb):
                break
            pos = sim.pathfinder.get_random_navigable_point()
            yaw = float(rng.integers(12))*math.pi/6
            current = use(sim,pos,yaw)
            if not .45 <= np.median(current["depth"][87:118,74:118]) < 2.8:
                continue
            i = len(views)
            assert np.array_equal(current["rgb"][...,:3],rgb[i])
            terminal = []
            for j, (_, plan) in enumerate(choices()):
                obs = use(sim,pos,yaw)
                reached = True
                for step, action in enumerate(plan,1):
                    before = sim.get_agent(0).get_state().position.copy()
                    obs = sim.step(ACTIONS[action])
                    after = sim.get_agent(0).get_state().position
                    if action == 1 and np.linalg.norm((after-before)[[0,2]]) < .22:
                        reached = False
                        break
                assert reached == bool(truth[i,j,0]) and step == int(truth[i,j,2])
                terminal.append(obs["rgb"][...,:3].copy())
            views.append(terminal)
        assert len(views)==len(rgb)
    finally:
        sim.close()
    private = HERE/"private"
    private.mkdir(mode=0o700,exist_ok=True)
    np.savez_compressed(private/f"terminal_{room}.npz", images=np.asarray(views))


if __name__ == "__main__":
    os.umask(0o077)
    run(int(sys.argv[1]))
