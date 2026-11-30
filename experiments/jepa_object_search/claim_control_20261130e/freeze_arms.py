"""Create two private campaign specs derived from the previous validated evaluation environment."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RT = ROOT/"mapping_runtime"
sys.path.insert(0,str(RT/"batch"))
import paired


if __name__=="__main__":
    os.umask(0o077)
    seed = paired.data(RT/"pilots/opening_verify_first2_20261130c/spec.json")
    additional = [HERE/name for name in ("consensus.py","corroborate.py","controlled_agent.py")]
    additional += [ROOT/"claim_control_identity_20261130e/cross_view.py",ROOT/"claim_control_vision_20261130e/visual_gate.py",
                   ROOT/"b_verification/detector_run/groundingdino/config/GroundingDINO_SwinT_OGC.py"]
    modeldir = ROOT/"models/pinverify/Qwen3-VL-4B-Instruct"
    additional += sorted(f for f in modeldir.iterdir() if f.suffix in (".json",".txt"))
    weights = sorted(modeldir.glob("*.safetensors"))+[ROOT/"b_verification/detector_run/weights/groundingdino_swint_ogc.pth"]
    assert len(weights)>1 and all(p.is_file() for p in additional+weights)
    spec=dict(seed,adapter_root=str(HERE),source=str(HERE/"controlled_agent.py"),
              checkpoints=sorted(set(seed["checkpoints"])|set(map(str,weights))),
              config=sorted(set(seed["config"])|set(map(str,additional))))
    hashes={}
    for name in ("MatchedTurnAgent","SharedClaimAgent"):
        obj=dict(spec,agent="controlled_agent:"+name)
        path=HERE/("private_"+name+".json")
        if not path.exists():
            paired.write(path,obj)
        assert paired.config(path)==obj
        hashes[name]=paired.digest(path)
    common = {str(p.relative_to(ROOT)):paired.digest(p) for p in additional+weights}
    receipt=dict(arms=hashes,base_spec=paired.digest(RT/"pilots/opening_verify_first2_20261130c/spec.json"),
                 new_component_hashes=common,distinct_spec_fields=["agent"],full_episodes_launched=0)
    (HERE/"arm_specs.json").write_text(json.dumps(receipt,indent=2)+"\n")
