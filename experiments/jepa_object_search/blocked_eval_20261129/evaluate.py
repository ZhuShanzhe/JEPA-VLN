"""Run paired inspection episodes against the previous frozen Habitat physics and scoring."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "low_eval_20261129"
POLICY = ROOT / "blocked_reroute_20261129"
os.environ["LOW_EVAL_REVISION"] = "final"
sys.path[:0] = [str(OLD), str(POLICY)]
from low_panel import tasks, read


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(arm, extra):
    prior = read(OLD / "final_panel_design.json")
    for name, digest in prior["sha256"].items():
        if not name.startswith("tasks_"):
            assert sha(ROOT / name) == digest, name
    controls = hashlib.sha256()
    for suite in ("72", "94"):
        h = hashlib.sha256()
        for i in range(3):
            house, items = tasks(suite, i)
            for n, p, b in items:
                h.update(f"{house}/{n}/{b}:".encode())
                h.update(hashlib.sha256(p.read_bytes()).digest())
                for ref in ("grid", "cached_pitch"):
                    path = OLD / "private_final" / suite / ref / house / n / "score.json"
                    controls.update(path.read_bytes())
        assert h.hexdigest() == prior["sha256"]["tasks_" + suite]
    python_files = sorted(POLICY.glob("*.py"))
    if arm == "control_replay": python_files = []
    else: assert (POLICY / "blocked_inspection.py") in python_files
    files = python_files + [HERE / "evaluate.py", OLD / "final_panel_design.json"] + [ROOT / x for x in extra]
    design = dict(arm=arm, previous_fingerprint=sha(OLD / "final_panel_design.json"),
                  task_fingerprints={s:prior["sha256"]["tasks_"+s] for s in ("72","94")},
                  source={str(p.relative_to(ROOT)):sha(p) for p in files},
                  accepted_control_fingerprint=controls.hexdigest())
    path = HERE / (arm + "_freeze.json")
    if path.exists():
        assert read(path) == design
    else:
        write(path, design)


def run(arm, suite, index):
    import torch
    from threadpoolctl import threadpool_limits
    from score_paired import box_grade
    frozen = read(HERE / (arm + "_freeze.json"))
    for name, sig in frozen["source"].items():
        assert sha(ROOT / name) == sig, name
    torch.set_num_threads(1)
    if arm == "control_replay":
        from low_inspection import load_low_inspection
        actor = load_low_inspection("cached_pitch")
    elif arm == "frozen":
        from blocked_inspection import load_blocked_inspection
        actor = load_blocked_inspection()
    else:
        actor = load_trained()
    house, items = tasks(suite, index)
    folder = HERE / "private" / arm / suite / house
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HABITAT_SIM_LOG="quiet", MAGNUM_LOG="quiet", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(dir=folder) as tmp, threadpool_limits(limits=1):
        packet = Path(tmp)/"frame.npz"
        proc = subprocess.Popen([str(ROOT/"simulation/habitat-env/bin/python"), "-u", str(OLD/"low_panel.py"), "sim",
                                 "--suite", suite, "--index", str(index), "--packet", str(packet)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        def send(cmd, reply):
            proc.stdin.write(cmd + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                if line.strip() == reply:
                    return
            raise RuntimeError("Habitat worker failed before acknowledgement")
        try:
            for n, src, budget in items:
                dest = folder / n
                dest.mkdir(exist_ok=True)
                receipt = dest / "score.json"
                if receipt.exists():
                    continue
                acts, pitches, bumps = [], [], []
                def observe(cmd, act):
                    send(cmd, "observation_ready")
                    with np.load(packet) as f:
                        x,z,yaw = map(float, f["pose"])
                        frame = dict(x=x, z=z, yaw=yaw, rgb=f["rgb"], depth=f["depth"],
                                     bump=bool(f["bump"]), pitch_deg=int(f["pitch_deg"]), episode=house+"/"+n,
                                     floor=0, frame_id=len(acts))
                    acts.append(act); pitches.append(frame["pitch_deg"]); bumps.append(frame["bump"])
                    return frame
                with np.load(src) as s:
                    box = s["box"].tolist()
                source = observe("source " + n, 0)
                result = actor.run(source, box, budget-18, budget, lambda a:observe("act "+str(a), a), dest)
                used = len(acts) - 1
                assert result["actions_used"] == used <= budget
                assert pitches[-1] == 0 and acts.count(4) == acts.count(5)
                low = result["low_counts"]
                assert low.get("probes_on_known_clear",0) == 0
                assert sum(bumps) == low.get("forward_stalls",0)
                assert acts.count(4) == low.get("new_probe_pairs",0)
                # The separate simulator releases semantic masks only after navigation has terminated.
                send("score final", "scoring_ready")
                with np.load(packet.with_suffix(".gt.npz")) as gt:
                    masks = np.unpackbits(gt["masks"],axis=1).reshape(-1,192,192)
                assert len(masks) == used+1
                outcome = "unreported"
                if result["status"] == "confirmed":
                    saved = read(dest / "confirmed/evidence.json")
                    assert saved["step"] == used
                    npx, inside, iou = box_grade(masks[-1], saved["box"])
                    outcome = "correct" if npx>=369 and 2*inside>=npx and iou>=.30 else "false"
                clear = (masks.sum(axis=(1,2))>=369) & (np.asarray(pitches)==0)
                first = low.get("first_recovery_step")
                if first is not None:
                    assert 0<=first<=used
                flags = dict(ever_clear_level=bool(clear.any()), clear_after_recovery=bool(
                    first is not None and clear[first+1:].any()), clear_at_trigger=bool(first is not None and clear[first]))
                record = dict(status=result["status"], outcome=outcome, actions=used, bumps=sum(bumps), forward=acts.count(1),
                              down=acts.count(4), up=acts.count(5), low=low, **flags)
                write(dest/"trace.json", dict(actions=acts, bumps=bumps, pitch_deg=pitches, low_counts=low,
                                              posthoc_clear_level=clear.tolist()))
                write(receipt,record)
        finally:
            proc.stdin.close()
            if proc.wait(timeout=60)!=0:
                raise RuntimeError("Habitat worker exited abnormally")


def load_trained():
    from blocked_inspection import load_blocked_inspection
    sys.path.insert(0, str(ROOT / "blocked_training_20261129"))
    from blocked_ranker import BlockedRanker
    return load_blocked_inspection(ranker=BlockedRanker())


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze","run"])
    ap.add_argument("--arm", choices=["frozen","trained","control_replay"], default="frozen")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--suite", choices=["72","94"])
    ap.add_argument("--index", type=int, choices=range(3))
    a=ap.parse_args()
    if a.cmd == "freeze":
        freeze(a.arm,a.extra)
    else:
        run(a.arm,a.suite,a.index)
