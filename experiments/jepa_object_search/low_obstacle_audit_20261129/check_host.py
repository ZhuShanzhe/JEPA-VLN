"""Smoke test horizontal exploration, charged pitch, and handoff to actual JEPA on Habitat frames."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from low_navigation import LowNavigation, ROOT

HERE = Path(__file__).resolve().parent
PANEL = ROOT / "low_eval_20261129" / "low_panel.py"


def run():
    torch.set_num_threads(1)
    host = LowNavigation()
    house = json.loads((ROOT / "layout_audit_20261129/fresh_design.json").read_text())["houses"][0]
    outputs = []
    empty = np.zeros((3, 3), bool)
    grid = SimpleNamespace(origin=(-1., -1.), res=.1, unit_per_m=1., free=empty,
                           geometry_observed=empty.copy(), obstacle=empty.copy())
    env = dict(os.environ, HABITAT_SIM_LOG="quiet", MAGNUM_LOG="quiet")
    env.pop("PYTHONPATH", None)
    env.pop("LD_LIBRARY_PATH", None)
    for idx in (0, 1):
        episode = f"host-seeded-{idx}"
        agent = SimpleNamespace(episode_id=episode, pose_free=True, _frontier_grid=grid,
                                _frontier_scale=1., align_R=np.eye(3))
        ledger = []
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            packet = Path(tmp) / "packet.npz"
            command = [str(ROOT / "simulation/habitat-env/bin/python"), "-u", str(PANEL), "sim",
                       "--suite", "72", "--index", "0", "--packet", str(packet)]
            proc = subprocess.Popen(command, env=env, text=True, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE)

            def request(cmd):
                proc.stdin.write(cmd + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    if line.strip() == "observation_ready":
                        break
                else:
                    raise RuntimeError("missing simulator packet")
                with np.load(packet) as obs:
                    x, z, yaw = map(float, obs["pose"])
                    frame = dict(x=x, z=z, yaw=yaw, rgb=obs["rgb"], depth=obs["depth"],
                                 pitch_deg=float(obs["pitch_deg"]), bump=bool(obs["bump"]))
                step = len(ledger)
                ledger.append(cmd)
                agent._frontier_pose = (z, -x, yaw)
                agent._last_frontier_step = step
                agent._frontier_revision = step + 1
                return SimpleNamespace(episode_id=episode, step_count=step), frame

            def move_base(act):
                assert act in (1, 2, 3)
                return request(f"act {act}")

            def move_camera(pitch):
                assert pitch in (-65., 0.)
                return request("act 4" if pitch == -65 else "act 5")

            try:
                pair = request(f"source {idx}")
                host.on_exploration(agent, *pair)
                for pitch in (-65., 0.):
                    pair = move_camera(pitch)
                    start = host.on_exploration(agent, *pair)
                memory = start["low_map"]
                assert memory.world.cells
                initial_state = memory.sweep(0., 0., 0.)["state"]
                with np.load(ROOT / "layout_audit_20261129/private_fresh/starts" / house /
                             f"{idx}.npz") as src:
                    box = src["box"].tolist()
                budget = (22, 26)[idx]
                try:
                    host.inspect(agent, lambda: pair, move_base, None, box, budget-18,
                                 budget, Path(tmp))
                except ValueError as exc:
                    assert "pitch action" in str(exc)
                else:
                    raise AssertionError("missing actuator should be detected before motion")
                assert len(ledger) == 3
                out = host.inspect(agent, lambda: pair, move_base, move_camera, box, budget-18,
                                   budget, Path(tmp))
                local = ledger[3:]
                assert len(local) == out["actions_used"] <= budget
                assert local.count("act 4") == local.count("act 5")
                assert out["low_counts"].get("probes_on_known_clear", 0) == 0
                outputs.append(dict(exploration_actions=2, local_actions=len(local),
                                    local_looks=local.count("act 4"), initial_low_state=initial_state,
                                    status=out["status"]))
            finally:
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("simulation error")
    result = dict(host_checks=outputs, protocol="Two Habitat starts, real local actor and cameras; "
                  "controlled native registration from odometry and an otherwise empty native map. "
                  "Prior exploration pays two camera actions separately. Interface test only.")
    (HERE / "host_check.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run()
