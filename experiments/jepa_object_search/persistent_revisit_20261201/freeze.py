"""Prepare the new runnable configuration beside the previously frozen benchmark."""
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"mapping_runtime/batch"))
import paired


if __name__=="__main__":
    os.umask(0o077)
    parent=ROOT/"claim_fixed_budget_20261201/private_FixedBudgetJepaAgent.json"
    locked=paired.data(parent.parent/"freeze.json")
    assert paired.digest(parent)==locked["arms"]["FixedBudgetJepaAgent"]["spec"]
    base=paired.config(parent)
    sources=[HERE/"persistent_agent.py",HERE/"view_worker.py",parent.parent/"fixed_budget.py"]
    spec=dict(base,adapter_root=str(HERE),source=str(sources[0]),agent="persistent_agent:PersistentRevisitAgent",
              config=sorted(set(base["config"])|set(map(str,sources))))
    output=HERE/"private_PersistentRevisitAgent.json"
    if not output.exists():
        paired.write(output,spec)
    assert paired.config(output)==spec
    public=dict(source_sha256={p.name:paired.digest(p) for p in sources},spec_default_steps=locked["budget"],
                base_spec_sha256=paired.digest(parent),spec_sha256=paired.digest(output))
    (HERE/"freeze.json").write_text(json.dumps(public,indent=2)+"\n")
