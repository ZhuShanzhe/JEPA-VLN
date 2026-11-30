"""Inspect scoped launch configuration filenames and active process arguments; do not export private values."""
from collections import Counter
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LAUNCH_SUFFIX={".py",".sh",".bash",".env",".yaml",".yml",".toml",".ini",".conf",".service",".timer"}
DIRECT=re.compile(r"report_evidence_20261130|(?:conservative_agent|advisory_prompt_agent|report_agent|review_agent)(?:[.:]| import )|(?:Native)?(?:StationEvidence|AdvisoryPrompt|IndependentReview|ReportRecheck|ReportEvidence)Agent|archived_evidence_continue_agent")
COMPAT=re.compile(r"(?:evidence_continue_agent|subquota_agent)(?:[:.]| import )")


def launch_files(path):
    if not path.exists():return []
    if path.is_file():return [path]
    return [p for p in path.rglob("*") if p.is_file() and not p.is_symlink() and
        (p.suffix in LAUNCH_SUFFIX or p.name in ("spec.json","arm.json","config.json")) and p.stat().st_size<1_000_000]


def main():
    targets={n:ROOT/n for n in ("ops","most_live_comparison","most_live_revisit","mapping_runtime/batch","mapping_runtime/pilots")}
    targets.update({"system_cron":Path("/etc/cron.d"),"system_crontab":Path("/etc/crontab"),
                    "systemd":Path("/etc/systemd/system"),"root_crontab":Path("/var/spool/cron/crontabs/root")})
    counts=Counter()
    direct=[];compatible=[];historical_inputs=0
    for key,path in targets.items():
        for p in launch_files(path):
            counts[key]+=1
            s=p.read_text(errors="replace")
            if DIRECT.search(s):
                # Twelve old pilot manifests list jepa_report_v19/report_agent.py
                # as a frozen input. Preserve them and distinguish actual launch bindings.
                spec=json.loads(s) if key=="mapping_runtime/pilots" and p.name=="spec.json" else None
                if (isinstance(spec,dict) and "jepa_report_v19/report_agent.py" in str(spec.get("config",[]))
                    and not DIRECT.search(json.dumps({k:v for k,v in spec.items() if k!="config"}))
                    and not DIRECT.search(json.dumps([x for x in spec["config"] if "jepa_report_v19/report_agent.py" not in str(x)]))):
                    historical_inputs+=1
                else:direct.append((key,p.name))
            if COMPAT.search(s):compatible.append((key,p.name))
    processes=Counter()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():continue
        try:
            command=(proc/"cmdline").read_bytes().decode(errors="replace").replace("\0"," ")
        except (OSError,PermissionError):continue
        if DIRECT.search(command):processes["archive_direct"]+=1
        elif COMPAT.search(command):processes["compatible"]+=1
    result={"inspected_launch_files":dict(counts),"direct_archived_launch_refs":direct,
            "compatible_launch_refs":compatible,"historical_frozen_inputs_only":historical_inputs,
            "process_reference_counts":dict(processes)}
    (HERE/"launch_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
    if direct or processes["archive_direct"]:raise RuntimeError("Investigate an active archived-entry reference before release")


if __name__=="__main__":main()
