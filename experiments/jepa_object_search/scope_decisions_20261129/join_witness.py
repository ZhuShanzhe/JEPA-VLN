"""Join conditional pool visibility and the independent first-blockage counterfactuals by case."""
import json
from collections import Counter,defaultdict
from pathlib import Path
from summary import HERE

def read(f):
    return json.loads(f.read_text())


def main():
    out=defaultdict(Counter)
    for folder in sorted((HERE/"private/frozen").glob("*/*/*")):
        if not (folder/"score.json").exists():
            continue
        r=read(folder/"score.json")
        if r["clear_after_recovery"]:
            continue
        scope=HERE.parent/"scope_witness_20261129"
        suite,house,name=folder.relative_to(HERE/"private/frozen").parts
        case=Path(suite)/house/(name+".json")
        first=read(scope/"private"/case)
        turns=read(scope/"private_turns"/case)["turn_steps"]
        if turns is not None:
            witness="turn" if turns else "area_at_obstruction"
        elif first["strict"]:
            witness="strict_movement"
        elif first["physical"]:
            witness="physical_only"
        elif (scope/"private_short"/case).exists() and not read(scope/"private_short"/case)["visible"]:
            witness="proven_no_remaining_view"
        else:
            witness="unverified"
        low=r["low"]
        stage="no_selection" if not low.get("recovery_waypoints") else ("no_arrival" if not low.get("recovery_reached") else "arrival")
        cells=read(folder/"pools_all.json") if (folder/"pools_all.json").is_file() else []
        pool=("chosen_clear" if any(x["chosen_seen"] for x in cells) else
              "alternate_clear" if any(x["any_seen"] for x in cells) else "no_clear")
        out[stage][witness+"/"+pool+"/"+r["outcome"]+("/earlier_area" if r["ever_clear_level"] else "/never_area")]+=1
    assert sum(sum(x.values()) for x in out.values())==51
    (HERE/"joint_witness.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)

if __name__=="__main__":
    main()
