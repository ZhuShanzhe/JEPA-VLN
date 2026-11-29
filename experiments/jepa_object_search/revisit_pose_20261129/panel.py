"""Run the previous 166-task closed-loop panel with only the visit-memory policy replaced."""
from pathlib import Path
import argparse
import os
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREVIOUS=ROOT/"joint_eval_20261129"
sys.path.insert(0,str(PREVIOUS))
import joint_panel as panel


def freeze():
    panel.register()
    original = panel.read(PREVIOUS/"joint_freeze.json")["source"]
    for rel, signature in original.items():
        assert panel.sha(ROOT/rel)==signature, rel
    code = ["view_memory.py","joint_waypoint.py","panel.py","check_memory.py"]
    design = dict(arm="joint", source={**original,**{str((HERE/f).relative_to(ROOT)):panel.sha(HERE/f) for f in code}},
                  prior_freeze=panel.sha(PREVIOUS/"joint_freeze.json"), task_fingerprints=panel.read(PREVIOUS/"panel_design.json")["task_hashes"])
    f=HERE/"joint_freeze.json"
    if f.exists():
        assert panel.read(f)==design
    else:
        panel.write(f,design)


def install():
    sys.path[:0]=[str(HERE),str(panel.ROUTE),str(panel.TRAIN)]
    import blocked_inspection
    from inspection import load_layout_inspection
    import joint_waypoint
    assert Path(joint_waypoint.__file__).resolve().parent==HERE
    assert Path(blocked_inspection.__file__).resolve().parent==panel.ROUTE
    panel.physics.HERE=HERE
    panel.physics.load_trained=blocked_inspection.load_blocked_inspection


if __name__=="__main__":
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument("cmd",choices=["freeze","run"])
    cli.add_argument("--suite",choices=["72","94"])
    cli.add_argument("--index",type=int,choices=range(3))
    a=cli.parse_args()
    if a.cmd=="freeze":
        freeze()
    else:
        install()
        panel.physics.run("joint",a.suite,a.index)
