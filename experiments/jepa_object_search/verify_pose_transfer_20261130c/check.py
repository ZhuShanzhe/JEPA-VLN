"""Offline scoring of all models before attaching the official same-instance position test."""
from collections import Counter
import json
import numpy as np
from scoring import HERE, ROOT, DetourRanker, FrozenImageEncoder, features, supported_footprints
from verification_ranker import VerificationRanker


def run():
    encoder=FrozenImageEncoder()
    old=DetourRanker()
    jepa=VerificationRanker()
    direct=VerificationRanker(ROOT/"verification_view_20261130c"/"private_direct.pt")
    totals={}
    for src in sorted((HERE/"private").glob("*/*.npz")):
        with np.load(src) as d:
            curr,x,plans,allow=features(d["rgb"],d["crop"],d["box"],d["anchor"],d["cells"],encoder)
            scores={"old":old.score(curr,x,mode="track"),"jepa":jepa.score(curr,x)["utility"],
                    "direct":direct.score(curr,x)["utility"],"shortest":-np.array([len(p) for p in plans])}
            assert all(np.isfinite(v).all() and len(v)==len(plans) for v in scores.values())
            y=d["outcomes"]
            assert d["initial_distance"]>.25
            short=allow & np.array([len(a)<=6 for a in plans])
            pref=short & supported_footprints(plans,d["cells"])
            if not pref.any():pref=short
            for cohort,ids in (("all",np.arange(len(plans))),("known_free",np.flatnonzero(allow)),
                               ("six_action_review",np.flatnonzero(short)),("footprint_preference",np.flatnonzero(pref))):
                out=totals.setdefault(cohort,{})
                counts=out.setdefault("pool",Counter())
                counts["starts"]+=1;counts["routes"]+=len(ids)
                if not len(ids): continue
                counts["with_candidates"]+=1
                hit=(y[:,0]>0)&(y[:,1]>=103)&(y[:,2]<=.25)
                counts["has_joint_solution"]+=int(hit[ids].any())
                strict=hit & (y[:,1]>=369)
                counts["has_joint_369_solution"]+=int(strict[ids].any())
                for k,s in scores.items():
                    idx=ids[np.argmax(np.asarray(s)[ids])]
                    v=out.setdefault(k,Counter())
                    v["reached"]+=int(y[idx,0])
                    v["same_instance_clear"]+=int(y[idx,0] and y[idx,1]>=103)
                    v["same_instance_report_distance"]+=int(y[idx,0] and y[idx,2]<=.25)
                    v["joint"]+=int(hit[idx]);v["actions"]+=int(y[idx,3])
                    v["joint_369"]+=int(strict[idx])
                    if cohort in ("six_action_review","footprint_preference"):
                        label=k if cohort=="six_action_review" else "foot_"+k
                        path=src.with_suffix("."+label+".json")
                        path.write_text(json.dumps(dict(actions=list(plans[idx]),expected=y[idx].tolist())))
    (HERE/"transfer.json").write_text(json.dumps(totals,indent=2)+"\n")
    print(totals)


if __name__=="__main__":
    run()
