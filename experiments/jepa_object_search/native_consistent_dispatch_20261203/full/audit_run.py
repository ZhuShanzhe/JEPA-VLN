"""Use identical release replay and source-at-report verification for this isolated trial."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"native_pending_dispatch_20261203/full"
sys.path.insert(0,str(BASE))
mode,token=sys.argv[1:]
if mode=="physical":
    import audit
    audit.HERE=HERE
    audit.audit(token)
elif mode=="source":
    import evidence_sources
    evidence_sources.HERE=HERE
    evidence_sources.main(token)
else:
    raise ValueError(mode)
