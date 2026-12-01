"""Aggregate paired JEPA and direct-supervision opportunities using the same endpoint scorer."""
from collections import Counter
import hashlib
import json
from summarize import HERE,ROOT,read,contrast


def main():
    records=sum([read(HERE/f"private_heads_{h}.json") for h in range(5)],[])
    assert len(records)==56 and len({(r["index"],r["house"]) for r in records})==56
    # contrast names its reference slot "turn"; the input occupying that slot here is explicitly
    # the direct-supervision arm and all public field names are translated accordingly.
    pairs=[dict(jepa=r["jepa"],turn=r["direct"],house=r["house"]) for r in records]
    names={"turn":"direct","turn_only":"direct_only"}
    def diff(min_px,metric,start):
        return {names.get(k,k):v for k,v in contrast(pairs,min_px,metric,start).items()}
    outcomes={str(n):{k:{tag:diff(n,k,status) for tag,status in (
                    ("all",None),("initial_pass",True),("initial_fail",False))}
                    for k in ("joint","visible")} for n in (103,369)}
    costs={}
    for arm in ("jepa","direct"):
        counts=Counter(a for r in records for a in r[arm]["actions"])
        costs[arm]=dict(actions=sum(counts.values()),forward=counts[1],left=counts[2],right=counts[3],
                        bumps=sum(sum(r[arm]["bumps"]) for r in records),
                        worker_outputs=dict(Counter(reason for r in records for reason in r[arm]["reasons"])))
        assert costs[arm]["actions"]==56*6
    layouts=Counter(tuple(r["jepa"]["actions"])==tuple(r["direct"]["actions"]) for r in records)
    frozen=read(ROOT/"verification_view_20261130c"/"training.json")
    result=dict(rows=len(records),equal_motion_sequence=layouts[True],different_motion_sequence=layouts[False],
                identical_initial_inputs=sum(r["jepa_input_hashes"][0]==r["direct_input_hashes"][0] for r in records),
                matching_input_packets_checked_until_divergence=sum(r["matching_inputs_before_policy_divergence"] for r in records),
                costs=costs,outcomes=outcomes,position_only=diff(103,"position",None),
                source_hashes={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
                               ("paired.py","compare_heads.py","pair_worker.py","score_heads.py","summarize.py")},
                checkpoint_sha256={name:frozen["arms"][name]["sha256"] for name in ("direct","verification")})
    assert result["identical_initial_inputs"]==56
    (HERE/"head_acceptance.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["outcomes"]))


if __name__=="__main__":main()
