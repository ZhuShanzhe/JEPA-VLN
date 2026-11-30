"""Create the independent V2 candidate registration without mutating either earlier spec."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V1=ROOT/"most_resume_20261130"
sys.path.insert(0,str(V1))
from build_spec import sha


def main():
    version1=V1/"candidate_spec.json"
    frozen=V1/"resume_freeze.json"
    v1_hashes=json.loads(frozen.read_text())
    assert sha(version1)==v1_hashes["candidate_spec_sha256"]
    for p,h in v1_hashes["runtime"].items():assert sha(V1/p)==h,p
    native=ROOT/"most_live_revisit/runtime_freeze.json"
    assert sha(native)==v1_hashes["previous_runtime_freeze_sha256"]
    native_hashes=json.loads(native.read_text())
    for group in ("files","external_weights"):
        for p,h in native_hashes[group].items():assert sha(ROOT/p)==h,p
    old=json.loads(version1.read_text())
    src=[HERE/"align_agent.py",HERE/"align_plan.py",ROOT/"most_resume_yaw_20261130/yaw_evidence.py"]
    config=sorted({*old["config"],str(version1),str(frozen),*map(str,src)})
    spec=dict(old,agent="align_agent:AlignedRevisitAgent",source=str(src[0]),
              adapter_root=str(HERE),config=config)
    candidate=HERE/"candidate_spec.json"
    txt=json.dumps(spec,indent=2,sort_keys=True)+"\n"
    record=dict(v1_freeze_sha256=sha(frozen),v1_candidate_sha256=sha(version1),
                original_live_freeze_sha256=sha(native),inherited_checkpoints=len(old["checkpoints"]),
                native_config_file_count=len(config),runtime={str(p.relative_to(ROOT)):sha(p) for p in src},
                candidate_spec_sha256=hashlib.sha256(txt.encode()).hexdigest())
    for p,s in ((candidate,txt),(HERE/"align_freeze.json",json.dumps(record,indent=2,sort_keys=True)+"\n")):
        if p.exists():
            if p.read_text()!=s:raise ValueError("Candidate already frozen: "+p.name)
        else:p.write_text(s)
    print(json.dumps(record))


if __name__=="__main__":
    main()
