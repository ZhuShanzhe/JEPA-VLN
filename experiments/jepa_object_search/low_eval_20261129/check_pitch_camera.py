"""Check native render before, during and after each charged camera tilt from frozen sources."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from low_panel import HERE,ROOT,tasks


def main():
    receipts=[]
    for suite in ("72","94"):
        for i in range(3):
            house,items=tasks(suite,i)
            with tempfile.TemporaryDirectory(dir=HERE) as where:
                packet=Path(where)/"obs.npz"
                env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",HABITAT_SIM_LOG="quiet",MAGNUM_LOG="quiet")
                proc=subprocess.Popen([str(ROOT/"simulation/habitat-env/bin/python"),"-u",str(HERE/"low_panel.py"),"sim","--suite",suite,"--index",str(i),"--packet",str(packet)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
                try:
                    def observe(cmd):
                        proc.stdin.write(cmd+"\n");proc.stdin.flush()
                        for ln in proc.stdout:
                            if ln.strip()=="observation_ready":break
                        else:raise RuntimeError("no frame")
                        with np.load(packet) as s:return {k:s[k] for k in s.files}
                    for n,_,_ in (items[0],items[len(items)//2],items[-1]):
                        source=observe("source "+n);pitched=observe("act 4");restored=observe("act 5")
                        assert int(source["pitch_deg"])==0 and int(pitched["pitch_deg"])==-65 and int(restored["pitch_deg"])==0
                        assert np.allclose(source["pose"],pitched["pose"]) and np.allclose(source["pose"],restored["pose"])
                        assert not np.array_equal(source["depth"],pitched["depth"])
                        assert np.array_equal(source["rgb"],restored["rgb"]) and np.array_equal(source["depth"],restored["depth"])
                        dm=np.abs(source["depth"]-pitched["depth"])
                        receipts.append(float(np.mean(dm>.05)))
                finally:
                    proc.stdin.close()
                    assert proc.wait(timeout=45)==0
    report=dict(houses=6, matched_triplets=len(receipts),charged_actions=2*len(receipts),median_fraction_of_pixels_depth_changed_over_5cm=float(np.median(receipts)),original_rgb_and_depth_restored_exactly=len(receipts),preserved_body_pose=len(receipts))
    (HERE/"camera_acceptance.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__=="__main__":main()
