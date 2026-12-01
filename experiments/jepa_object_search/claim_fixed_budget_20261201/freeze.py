"""Freeze each extension against its corresponding original private arm spec."""
from hashlib import sha256
import json
from pathlib import Path
import os
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/'claim_control_20261130e'
sys.path.insert(0,str(ROOT/'mapping_runtime/batch'))
import paired


if __name__=='__main__':
    os.umask(0o077); summaries={}; specs=[]
    for old,new in [('MatchedTurnAgent','FixedBudgetTurnAgent'),('SharedClaimAgent','FixedBudgetJepaAgent')]:
        base_path=OLD/('private_'+old+'.json')
        base=paired.config(base_path)
        source=HERE/'fixed_budget.py'
        spec=dict(base,adapter_root=str(HERE),agent='fixed_budget:'+new,source=str(source),
                  config=sorted(set(base['config'])|{base['source'],str(source)}))
        path=HERE/('private_'+new+'.json')
        if not path.exists():paired.write(path,spec)
        assert paired.config(path)==spec
        specs.append(spec)
        summaries[new]=dict(base=paired.digest(base_path),spec=paired.digest(path))
    assert {k for k in specs[0] if specs[0][k]!=specs[1][k]}=={'agent'}
    (HERE/'freeze.json').write_text(json.dumps(dict(arms=summaries,source=paired.digest(source),budget=300),indent=2)+'\n')
