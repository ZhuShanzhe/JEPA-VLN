"""Paths, receipt checks, and immutable private/public output helpers for the fixed-horizon study."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
PANEL=RT/"pilots/jepa_round1_five_20261120/panel.json"
OLD=RT/"pilots/shared_claim_five_20261201"
FIXED=RT/"pilots/claim_fixed_five_20261201"
CASES={1:"时钟",21:"镜子",14:"画作",32:"白门",39:"灯"}
PROFILES=("native","old_turn","old_jepa","fixed_turn","fixed_jepa")
AGENTS={"old_turn":"controlled_agent:MatchedTurnAgent","old_jepa":"controlled_agent:SharedClaimAgent",
        "fixed_turn":"fixed_budget:FixedBudgetTurnAgent","fixed_jepa":"fixed_budget:FixedBudgetJepaAgent"}


def read(path):return json.loads(Path(path).read_bytes())


def lines(path):return [json.loads(line) for line in Path(path).read_bytes().splitlines() if line]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode() if not isinstance(data,bytes) else data
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(raw);tmp=Path(f.name)
    try:
        try:os.link(tmp,path)
        except FileExistsError:
            if path.read_bytes()!=raw:raise ValueError(f"Conflicting frozen audit for {path.name}")
    finally:tmp.unlink()


def case(n):
    assert digest(PANEL)=="ae7f55150231e0a7f8aed2a715970e78034215813e4844ce74df0e57c67a92d2"
    c,=[c for c in read(PANEL)["rows"] if c["ordinal"]==n]
    return c


def receipt_for(profile,c):
    if profile=="native":return Path(c["ref"])
    protocol,arm=profile.split("_")
    assert protocol in ("old","fixed") and arm in ("turn","jepa")
    return (FIXED if protocol=="fixed" else OLD)/arm/"accepted/second"/(c["episode_id"]+".json")


def evidence(profile,c):
    receipt=receipt_for(profile,c);r=read(receipt);result=Path(r["result"])
    assert digest(result)==r["result_sha256"] and r["episode_id"]==c["episode_id"]
    d=read(result);e,=d["episodes"];p=e["paper"];n=e["steps_taken"]
    assert not e["timed_out"] and p["status"]=="ok" and e["episode_id"]==r["episode_id"]
    assert e["required_target_count"]==c["quota"] and e["max_steps_budget"]==300 and 0<n<=300
    assert d["manifest"]["arguments"]["threshold"]==.25 and d["manifest"]["arguments"]["action_protocol"]=="goat"
    acts=[s["action"] for s in p["steps"]]
    assert len(acts)==n and [s["step"] for s in p["steps"]]==list(range(n))
    assert e["trajectory_positions"][0]["step"]==0 and e["trajectory_positions"][-1]["step"] in (n-1,n)
    assert [k for k,a in enumerate(acts) if a==6]==[a["step"] for a in e["report_events"]]
    if profile=="native":assert r["result_sha256"]==c["result_sha256"]
    else:
        assert r["arm"]=="second" and r["lock"]==digest(receipt.parents[2]/"lock.json")
        assert d["manifest"]["arguments"]["agent"]==AGENTS[profile]
        if profile.startswith("fixed_"):
            check=r["evidence"]["fixed_budget"]
            assert n==check["real_issued_actions"]==300 and not {0,9}.intersection(acts[:-1])
            assert check["reconciled_native_and_agent_trace"] and check["action_sequence_sha256"]==hashlib.sha256(bytes(acts)).hexdigest()
            assert check["last_action"]==acts[-1] and check["goal_met_by_300"]==e["success"]
            baseline=read(c["ref"])
            assert r["result_sha256"]!=baseline["result_sha256"] and result!=Path(baseline["result"])
            old=receipt_for(profile.replace("fixed_","old_"),c)
            if old.is_file():
                before=read(old)
                assert before["result_sha256"]!=r["result_sha256"] and before["run_id"]!=r["run_id"] and before["lock"]!=r["lock"]
    return r,result,e
