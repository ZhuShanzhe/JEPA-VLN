"""Check the native-turn verifier on previously saved images in other development houses."""
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from yaw_evidence import verify_yaw

HERE=Path(__file__).resolve().parent
RT=HERE.parent/"mapping_runtime"
cv2.setNumThreads(1)


def read(p):
    return json.loads(p.read_bytes())


def main():
    report={}
    for row in read(RT/"pilots/jepa_round1_five_20261120/panel.json")["rows"]:
        if row["ordinal"] not in (1,14,32):continue
        eid=row["episode_id"]
        ref=read(RT/"pilots/most_live_revisit_20261129/comparison/accepted/second"/(eid+".json"))
        path=Path(ref["result"])
        steps=read(path)["episodes"][0]["paper"]["steps"]
        trace=[json.loads(s) for s in (path.parent/"agent/action_trace.jsonl").read_text().splitlines()]
        pics=RT/"runs"/ref["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames")
        groups={a:[] for a in (1,2,3)}
        for i in range(len(trace)-1):
            action=trace[i]["actual_action"]["id"]
            a,b=trace[i]["mapping_frame_id"],trace[i+1]["mapping_frame_id"]
            if action not in groups or a is None or b is None or a==b:continue
            if action==1 and np.linalg.norm(np.array(steps[i]["position_before"])-steps[i+1]["position_before"])<.15:continue
            first,second=[pics/("rgb_%06d.jpg"%j) for j in (a,b)]
            if first.is_file() and second.is_file():
                groups[action].append((first,second))
        counts=Counter()
        for action,samples in groups.items():
            for idx in np.linspace(0,len(samples)-1,min(10,len(samples)),dtype=int):
                frames=[np.array(Image.open(p).convert("RGB")) for p in samples[idx]]
                for claim in (2,3):
                    good=verify_yaw(*frames,claim)["ok"]
                    role="true_turns" if claim==action else ("wrong_sign" if action in (2,3) else "actual_forward")
                    counts[role+"_tested"]+=1
                    counts[role+"_accepted"]+=int(good)
        report[str(row["ordinal"])]=dict(counts)
    print(report,flush=True)
    assert all(r["true_turns_tested"] and r["actual_forward_tested"] for r in report.values())
    (HERE/"archive_check.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
