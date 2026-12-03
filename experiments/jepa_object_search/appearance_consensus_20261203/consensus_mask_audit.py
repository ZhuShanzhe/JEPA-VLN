"""Recover the actual selected region and candidate ancestry from an accepted final run."""
import argparse
import os
import re
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"appearance_surface_20261203"))
from surface_mask_audit import audit, score


if __name__=="__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("recover","score"))
    parser.add_argument("--quarantine",help="ID of an excluded branch for separate post hoc diagnostics")
    args=parser.parse_args()
    if args.quarantine:
        assert re.fullmatch(r"[a-f0-9]{32}",args.quarantine)
        receipt=HERE/"trials/consensus"/args.quarantine/"quarantine.json"
        assert audit.read(receipt)["included_in_scores"] is False and not receipt.with_name("accepted.json").exists()
        run_id,=set(re.findall(r"breakpoint_[a-zA-Z0-9]{32}",receipt.with_name("run.log").read_text()))
        info={"run_id":run_id}
        output=HERE/"quarantined_mask_diagnostic_public.json"
    else:
        receipt,=(HERE/"trials/consensus").glob("*/accepted.json")
        info=audit.read(receipt)
        assert info["result_sha"]==audit.sha((receipt.parent/"branch.json").read_bytes())
        output=HERE/"consensus_mask_attribution_public.json"
    if args.mode=="recover":
        audit.recover(receipt.parent,info)
    else:
        score(receipt.parent,info,output=output,included_in_scores=not args.quarantine)
