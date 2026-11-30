"""Prepare a new native-runner specification and pin its source/weights. Never run the panel."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):digest.update(block)
    return digest.hexdigest()


def main():
    old_file=ROOT/"mapping_runtime/pilots/most_live_revisit_20261129/spec.json"
    old=json.loads(old_file.read_text())
    assert old["agent"]=="live_revisit_agent:LiveRevisitAgent"
    frozen=ROOT/"most_live_revisit/runtime_freeze.json"
    old_hashes=json.loads(frozen.read_text())
    assert set(old_hashes["weights"])<=set(old_hashes["files"])
    for paths in ("files","external_weights"):
        for p,h in old_hashes[paths].items():
            assert sha(ROOT/p)==h,p
    new_files=[HERE/p for p in ("resume_agent.py","resume_plan.py","resume_worker.py")]
    config=sorted({*old["config"],*map(str,new_files),str(old_file),str(frozen)})
    spec=dict(old,agent="resume_agent:ResumeRevisitAgent",source=str(new_files[0]),
              adapter_root=str(HERE),config=config)
    spec_text=json.dumps(spec,indent=2,sort_keys=True)+"\n"
    candidate=HERE/"candidate_spec.json"
    freeze_file=HERE/"resume_freeze.json"
    record=dict(previous_runtime_freeze_sha256=sha(frozen),previous_spec_sha256=sha(old_file),
                runtime={p.name:sha(p) for p in new_files},candidate_spec_sha256=hashlib.sha256(spec_text.encode()).hexdigest(),
                native_config_file_count=len(config),inherited_checkpoints=len(old["checkpoints"]))
    for p,txt in ((candidate,spec_text),(freeze_file,json.dumps(record,indent=2,sort_keys=True)+"\n")):
        if p.exists():
            if p.read_text()!=txt:raise ValueError(f"Candidate already frozen with a different content: {p.name}")
        else:p.write_text(txt)
    print(json.dumps(record))


if __name__=="__main__":
    main()
