"""Stop only this run after a sustained absence of relevant progress."""
import json
import os
from pathlib import Path
import signal
import time


STAGE = Path(__file__).resolve().parent
TRIAL = STAGE / "trial19"
NO_ACTION = 8 * 60


def load(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError,ValueError):
        return {}


def child_policy(driver):
    candidate=STAGE/"run_case.py"
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            parts=path.read_bytes().split(b"\0")
            parent=next(line.split()[1] for line in path.with_name("status").read_text().splitlines()
                        if line.startswith("PPid:"))
        except (OSError,StopIteration):
            continue
        if int(parent)==driver and os.fsencode(candidate) in parts and b"policy" in parts:
            return int(path.parent.name)
    return None


def last_relook():
    path=TRIAL/"output/case19_policy/agent/native_route_private.jsonl"
    try:
        lines=path.read_text().splitlines()
    except OSError:
        return (False,False,0)
    cue=plan=False
    for line in lines[-900:]:
        if any(event in line for event in ('unselected_relook_ready','reacquire_interrupt')):
            cue=True
        if '"event": "same_snapshot_jepa_view"' in line:
            plan=True
    useful=sum(any(f'"event": "{key}"' in line for key in (
        'same_snapshot_relook_action','reacquire_fresh_source','same_snapshot_jepa_view',
        'preserved_relook_review','reacquire_fresh_review_finished',
        'sightline_search_action','sightline_replan','sightline_same_instance_seen')) for line in lines)
    return cue,plan,useful


def active_failover():
    now=time.time()
    for root in ("astra_upper_private","astra_caption_private"):
        for marker in (TRIAL/root).glob("*/failover_active.json"):
            state=load(marker)
            if now<state.get("expires_at",0)<=now+405:
                return True
    return False


def main():
    driver=int((STAGE/"driver.pid").read_text())
    last_action=-1
    changed=time.monotonic()
    transport_progress=0.
    last_useful=0
    last_reports=None
    while Path(f"/proc/{driver}").exists():
        if (TRIAL/"finished.json").is_file():
            return
        progress=load(TRIAL/"progress_private.json")
        actions=progress.get("actions",-1)
        now=time.monotonic()
        if actions!=last_action:
            changed=now
            last_action=actions
        latest = max((p.stat().st_mtime for kind in ("astra_upper_private", "astra_caption_private")
                      for p in (TRIAL/kind).glob("*/accepted.json")), default=0.)
        if latest > transport_progress:
            changed=now
            transport_progress=latest
        cue,plan,useful=last_relook() if actions>=250 else (False,False,0)
        reports=progress.get('reports')
        reason=None
        if now-changed>=NO_ACTION:
            reason="eight_minutes_without_action_or_accepted_reply"
        # Finish this evaluation through the original action budget as long as actions still advance.
        if reason and not active_failover():
            pid=child_policy(driver)
            if pid is not None and (TRIAL/"finished.json").exists() is False:
                output=dict(reason=reason,actions=actions,reports=progress.get("reports"),
                            cue_seen=cue,plan_seen=plan,terminated_only_policy=pid)
                (TRIAL/"watchdog_stop.json").write_text(json.dumps(output))
                os.kill(pid,signal.SIGTERM)
                print(output,flush=True)
                return
        time.sleep(12)


if __name__=="__main__":
    os.umask(0o077)
    main()
