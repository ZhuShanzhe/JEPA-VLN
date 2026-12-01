"""Prepare only the original and JEPA audits, then write the verified five-task results."""
import fcntl
import json
import os
import subprocess
import time
from results import AUDIT,CASES,CERT,HERE,PROFILES,case,collect,markdown,put,receipt_for


def follow():
    while True:
        missing=[]
        for n in CASES:
            for profile in PROFILES:
                target=AUDIT/f"private/{profile}/case_{n}.json"
                if receipt_for(profile,case(n)).is_file() and not target.is_file():missing.append((profile,n))
        if missing:
            p,n=missing[0]
            with (HERE/f"private_replay_{p}_{n}.log").open("ab") as output:
                subprocess.run(["bash",str(AUDIT/"offline.sh"),p,str(n)],check=True,stdout=output,stderr=output)
        partial=collect(False)
        tmp=HERE/"progress.json.tmp"
        tmp.write_text(json.dumps(partial,indent=2,ensure_ascii=False)+"\n")
        tmp.replace(HERE/"progress.json")
        if partial["audited"]=={"native":5,"fixed_jepa":5} and CERT.is_file():
            confirmed=collect();put(HERE/"results.json",confirmed);put(HERE/"README.md",markdown(confirmed))
            print("five native and five JEPA reports verified",flush=True);return
        if not missing:time.sleep(60)


if __name__=="__main__":
    os.umask(0o077)
    with (HERE/"private_watch.lock").open("w") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit("observer already active")
        follow()
