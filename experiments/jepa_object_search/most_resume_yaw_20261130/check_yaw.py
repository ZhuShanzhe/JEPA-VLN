"""Validate action-conditioned rotation checks on the real mirror branch and its negatives."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from yaw_evidence import verify_yaw

here=Path(__file__).resolve().parent
frames=here.parent/"most_resume_analysis_20261130/private_rgb"
views=[np.array(Image.open(p).convert("RGB")) for p in sorted(frames.glob("current_*.png"))]
assert len(views)==5
checks={}
for direction,indices,action in (("left",range(4),2),("right",range(4,0,-1),3)):
    for i in indices:
        j=i+(1 if action==2 else -1)
        checks[f"{direction}_{i}"]=verify_yaw(views[i],views[j],action)
        checks[f"wrong_direction_{direction}_{i}"]=verify_yaw(views[i],views[j],5-action)
        checks[f"stationary_{direction}_{i}"]=verify_yaw(views[i],views[i],action)
checks["unrelated"]=verify_yaw(np.array(Image.open(frames/"past_00.png")),views[4],2)
checks["featureless"]=verify_yaw(np.zeros_like(views[0]),views[1],2)
checks["translation_command"]=verify_yaw(views[0],views[1],1)
print({k:(v["ok"],v.get("supported"),v.get("hull_fraction")) for k,v in checks.items()},flush=True)
assert all(r["ok"] == k.startswith(("left_","right_")) for k,r in checks.items())
(here/"yaw_check.json").write_text(json.dumps(checks,indent=2)+"\n")
