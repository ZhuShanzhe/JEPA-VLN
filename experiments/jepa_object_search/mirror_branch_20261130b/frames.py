"""Read the original RGB-camera poses. Locate when room cues first entered those views."""
from geometry import *
from evaluation.main.evaluator import _env_action
def main():
    env,item,ep,meta,reg,path=load()
    try:
        log=read(ROOT/"most_remaining_20261130/private/21/details.json")["frames"]
        d=[json.loads(s) for s in (path.parent/"agent/decision_trace.jsonl").read_text().splitlines()]
        lost=set(item.target_object_ids)-set(ep["reached_targets"])
        rid=reg[next(iter(lost))][1]
        door=[i for i,(lbl,r) in reg.items() if r==rid and lbl=="door"]
        floor=[i for i,(lbl,r) in reg.items() if r==rid and lbl in ("floor","carpet","rug")]
        other=[i for i,(lbl,r) in reg.items() if r==rid and lbl not in ("floor","wall","door","ceiling","unknown","carpet","rug")]
        obs=env.sim.get_sensor_observations()
        rows=[]
        for row in log:
            assert np.linalg.norm(env.sim.get_agent_state().position-row["p"])<.002
            im=obs["semantic"].squeeze()
            assert all(abs(int((im==i).sum())-row["pixels"][str(i)])<=1 for i in item.target_object_ids)
            def desc(ids):
                ys,xs=np.nonzero(np.isin(im,ids))
                return dict(px=len(xs),col_fraction=round(float(xs.mean()/320),3) if len(xs) else None)
            rows.append(dict(t=row["t"],door=desc(door),floor=desc(floor),contents=desc(other)))
            if 1<=row["a"]<=5:obs=env.step(_env_action(row["a"]))
        save(HERE/"private/room_cues.json",rows)
        windows={}
        for kind in ["door","floor","contents"]:
            for threshold in [1,103,512]:
                ix=[r["t"] for r in rows if r[kind]["px"]>=threshold]
                windows[kind+"_"+str(threshold)]=dict(count=len(ix),first=min(ix) if ix else None,last=max(ix) if ix else None,
                    max_pixels=max(r[kind]["px"] for r in rows),
                    high_level_steps_when_present=[q["step"] for q in d if q["step"] in ix])
        save(HERE/"room_cues.json",windows);print(windows,flush=True)
    finally:env.close()
if __name__=="__main__":main()
