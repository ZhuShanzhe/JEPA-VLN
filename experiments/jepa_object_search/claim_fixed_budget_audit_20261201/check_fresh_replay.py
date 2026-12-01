"""Re-execute the full new-run physical/320px replay path on an archived 300-action trajectory."""
from pathlib import Path
import os
from common import HERE,ROOT,case,evidence,receipt_for,read
from replay import load


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1"
    c=case(1);r,_,ep=evidence("old_jepa",c);eid=c["episode_id"]
    assert ep["steps_taken"]==300
    verifier=load("fixed_protocol_calibration",ROOT/"most_live_comparison/audit.py")
    verifier.HERE=HERE
    label="calibration_archive_clock"
    verifier.replay_one(c,label,receipt_for("old_jepa",c).parent)
    dest=HERE/"private"/label
    orig=ROOT/"most_live_comparison/private/shared_claim_jepa"
    for suffix,fields in (("visibility",("steps_replayed","thresholds","targets","max_position_error_m")),
                          ("audit",("credited","first_near","final_position_only","moderate"))):
        f=eid+"_"+suffix+".json";left=read(orig/f);right=read(dest/f)
        assert all(left[k]==right[k] for k in fields)
    print("reconstructed the same instance exposure/geometry across all 300 archived actions; no new-run credit")


if __name__=="__main__":main()
