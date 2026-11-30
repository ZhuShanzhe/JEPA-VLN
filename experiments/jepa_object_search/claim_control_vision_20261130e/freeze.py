"""Record the rule and untouched test cohort before the first test invocation."""
import hashlib
import json
from replay_visual import HERE,cases

out=HERE/"frozen.json"
record=dict(code_sha256=hashlib.sha256((HERE/"visual_gate.py").read_bytes()).hexdigest(),
            receipt_list_sha256=hashlib.sha256("\n".join(p.name for p in cases("heldout")).encode()).hexdigest(),
            heldout_episodes=len(cases("heldout")),selection="All native accepted episodes outside all five development houses",
            signals="Four CLIP crops: two tight, two wider; local box Grounding DINO, current RGB proposals and restricted feature correspondences",
            action="Request another look; uncertain frames do not positively corroborate; no hard rejection",
            registered_detector_support=0.45,current_detector_support=0.40,match_iou=0.25)
if out.exists():assert json.loads(out.read_text())==record
else:out.write_text(json.dumps(record,indent=2))
print(record)
