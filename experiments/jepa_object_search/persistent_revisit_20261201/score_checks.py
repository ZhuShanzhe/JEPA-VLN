"""Publish aggregate counts from the held-out camera and report interface checks."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


if __name__=="__main__":
    cases={n:read(HERE/f"private_claims_{n}.json") for n in (1,14,21,32,39)}
    rows=[e for c in cases.values() for e in c["events"]]
    old=[r for n in range(5) for r in read(HERE/f"private_views_{n}.json")]
    current=[r for n in range(5) for r in read(HERE/f"private_fallback_views_{n}.json")]
    assert len(old)==len(current)==56
    assert all(a["index"]==b["index"] and a["old"]==b["old"] for a,b in zip(old,current))
    def at(panel,method,threshold):
        return sum(any(v["pixels"]>=threshold and v["view_distance"]<=.25
                       for v in c[method]["samples"][1:]) for c in panel)
    res=dict(
        local_replay={
            "starts":len(current),
            "changed_action_sequences":sum(c["old"]["actions"]!=c["expanded"]["actions"] for c in current),
            "old":{f"px{t}":at(current,"old",t) for t in (103,369)},
            "unrestricted_expansion":{f"px{t}":at(old,"expanded",t) for t in (103,369)},
            "expanded_on_recovery":{f"px{t}":at(current,"expanded",t) for t in (103,369)},
            "fully_unknown_map":read(HERE/"private_blocked.json"),
        },
        archived_report_dispatch={
            "checked":len(rows),"official_out_of_range":sum(r["outside"] for r in rows),
            "held_out_of_range":sum(r["outside"] and r["held_for_contradiction"] for r in rows),
            "credited_instances_at_checks":sum(r["official_new"] for r in rows),
            "credited_instances_held":sum(r["official_new"] for r in rows if r["held_for_contradiction"]),
            "current_region_bound":sum(r["evidence_bound"] for r in rows),
        },
        controlled_interfaces=read(HERE/"private_contract.json"),
        archived_opening_scan=read(HERE/"private_early_mirror.json"),
        paid_calls=0,
    )
    (HERE/"acceptance.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res))
