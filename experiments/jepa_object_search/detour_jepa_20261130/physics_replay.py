"""Start a fresh simulator; replay all hidden starts and all identical action choices in one holdout house."""
import os
import sys
import json
from pathlib import Path
import collect as protocol
from collect import ROOT,HERE

if __name__=="__main__":
    os.umask(0o077)
    i=int(sys.argv[1])
    houses=json.loads((ROOT/"new_view_20261129/view_design.json").read_text())["cohorts"]["blind"]
    house=houses[i]
    old=HERE/"private_data"/("blind_"+house)/"index.json"
    protocol.HERE=HERE/"private_replay"
    protocol.collect("blind",house,36)
    fresh=protocol.HERE/"private_data"/("blind_"+house)/"index.json"
    a=json.loads(old.read_text());b=json.loads(fresh.read_text())
    assert len(a)==len(b)
    same=dict(reach=0,first=0,clear=0,new_region=0,cost=0,peak_pixels_exact=0,surface_gain_exact=0)
    for first,second in zip(a,b):
        assert (first["group"],first["initial_px"],first["pan_max"])==(second["group"],second["initial_px"],second["pan_max"])
        for x,y in zip(first["rows"],second["rows"]):
            assert x["actions"]==y["actions"]
            for stem,column in (("reach","reached"),("first","first"),("clear","clear"),("new_region","novel"),("cost","cost"),
                ("peak_pixels_exact","peak_pixels"),("surface_gain_exact","surface_gain")):
                same[stem]+=x[column]==y[column]
    record=dict(groups=len(a),routes=sum(len(t["rows"]) for t in a),exact=same)
    assert all(n==record["routes"] for n in same.values())
    (HERE/f"replay_{i+1}.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)
