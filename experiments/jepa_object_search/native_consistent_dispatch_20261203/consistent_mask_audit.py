"""Run the same source, actual native-disposition and report-attribution checks on the next arm."""
import argparse
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/"native_pending_dispatch_20261203"
sys.path.insert(0,str(BASE))
import pending_mask_audit as shared


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("recover","score"));p.add_argument("--quarantine")
    a=p.parse_args()
    trialroot=HERE/"trials/consistent_dispatch"
    if a.quarantine:
        assert re.fullmatch("[0-9a-f]{32}",a.quarantine)
        d=trialroot/a.quarantine
        assert shared.audit.read(d/"quarantine.json")["included_in_scores"] is False
        rid,=set(re.findall(r"breakpoint_[a-zA-Z0-9]{32}",(d/"run.log").read_text()))
        rec={"run_id":rid}
    else:
        receipt,=trialroot.glob("*/accepted.json");d=receipt.parent;rec=shared.audit.read(receipt)
        assert shared.audit.sha((d/"branch.json").read_bytes())==rec["result_sha"]
    if a.mode=="recover":shared.audit.recover(d,rec)
    else:
        shared.HERE=HERE
        shared.summarize(d,rec,not a.quarantine)
        result=HERE/("quarantined_mask_diagnostic_public.json" if a.quarantine else "pending_mask_attribution_public.json")
        print("Audited native selected surfaces",result.name)
