"""Category corroboration using the actual views acquired by up to eleven charged turns in place."""
import json
from pathlib import Path
from PIL import Image
import numpy as np
from claim_visual import VisualClaimVerifier

HERE=Path(__file__).resolve().parent


def main():
    model=VisualClaimVerifier()
    results={}
    try:
        for directory in sorted((HERE/"private_views").glob("*/*")):
            seen=[];events=[];first=None
            for yaw,path in enumerate(sorted(directory.glob("yaw*.jpg"))):
                rgb=np.asarray(Image.open(path).convert("RGB"))
                res=model.assess_rgb("clock",rgb,triggered=True,pending=True,yaw_deg=30*yaw,previous=seen)
                if res["decision"]=="unavailable":raise RuntimeError(res)
                if res["decision"]=="verified" and first is None:first=yaw
                events.append(dict(step=yaw,accepted=len(res["witnesses"]),detected=res["detected"],
                    maxima=max((r["score"] for r in res["witnesses"]),default=None),verdict=res["decision"]))
                seen.extend(res["witnesses"])
            results[directory.parent.name+"_"+directory.name]={"first_confirmed_after_turns":first,"steps":events}
    finally:model.close()
    (HERE/"view_probe.json").write_text(json.dumps(results,indent=2))
    print({k:v["first_confirmed_after_turns"] for k,v in results.items()})


if __name__=="__main__":main()
