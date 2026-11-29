"""Freeze four accepted comparisons and a separate, unscored prefix of the fifth."""
import argparse
import os
from audit import CAMPAIGN,HERE,PANEL,RT,analyse,lines,read,write


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--lamp-actions",type=int,required=True)
    cutoff=cli.parse_args().lamp_actions
    collected={}
    for row in read(PANEL)["rows"]:
        case=row["ordinal"]
        eid=row["episode_id"]
        marker=CAMPAIGN/"accepted/second"/(eid+".json")
        if case==39:
            assert not marker.exists()
            attempt=max((CAMPAIGN/"attempts/second"/eid).glob("*/started.json"),key=lambda p:p.stat().st_mtime)
            run=RT/"runs"/read(attempt)["run_id"]
            data,private=analyse(row["ref"],run,action_limit=cutoff)
            assert len(private)==cutoff and "experimental" not in data
            data.update(state="censored_unscored",reason="user_early_stop",cutoff_exclusive=cutoff)
            write(HERE/"private"/str(case)/"censored_timeline.json",private)
        else:
            accepted=read(marker)
            run=RT/"runs"/accepted["run_id"]
            data,private=analyse(row["ref"],run,accepted=accepted)
            data["state"]="accepted"
            write(HERE/"private"/str(case)/"timeline.json",private)
        collected[case]=data
    assert sum(v["state"]=="accepted" for v in collected.values())==4
    write(HERE/"four_accepted_and_lamp_prefix.json",collected)
    write(HERE/"status.json",collected)
    print([(case,v["state"],v["states"],v["counts"].get("different_from_native_and_executed",0))
           for case,v in collected.items()])


if __name__=="__main__":
    os.umask(0o077)
    main()
