"""Replay both frozen heads using the same worker, map history, budget, guard and fallback."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from paired import HERE, ROOT, OLD, METHOD, OnlineWorker, read, play, simulator, write_once, prior_walk


class TracedWorker(OnlineWorker):
    def __init__(self,packet,head):
        self.packet=packet
        self.packet_digests=[]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                 HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        for key in ("LD_LIBRARY_PATH","PYTHONPATH","PYTHONHOME"):env.pop(key,None)
        exe=ROOT.parent/"jepa_instance_bench_20261016/policy_env/bin/python"
        self.proc=subprocess.Popen([str(exe),"-u",str(HERE/"pair_worker.py"),head],env=env,
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        while True:
            line=self.proc.stdout.readline()
            if not line:raise RuntimeError("local worker closed at initialization")
            if line.strip()=="LIVE_READY":break

    def query(self,obs,cells,pose,reference,meta):
        answer=super().query(obs,cells,pose,reference,meta)
        h=hashlib.sha256(json.dumps(meta,sort_keys=True).encode())
        with np.load(self.packet) as fields:
            for key in sorted(fields.files):
                a=fields[key]
                h.update(f"{key}|{a.dtype}|{a.shape}|".encode())
                h.update(a.tobytes())
        self.packet_digests.append(h.hexdigest())
        return answer


def main(house):
    starts=read(METHOD/"private"/str(house)/"starts.json")
    prior=read(HERE/f"private_{house}.json")
    episode=read(ROOT/"mapping_runtime/pilots/jepa_round1_five_20261120/panel.json")["rows"][house]
    scene,=Path(os.environ["SCENE_ROOT"]).glob("*"+episode["scene"]+"*/*.basis.glb")
    goals=read(Path(os.environ["MOST_DATASET_DIR"])/episode["scene"]/"goals.json")["goals"]
    views={g["object_id"]:np.array([v["agent_state"]["position"] for v in g["view_points"]],np.float32) for g in goals.values()}
    sim=simulator(scene);ag=sim.get_agent(0);rows={}
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            for key,head in (("jepa","verification"),("direct","direct")):
                worker=TracedWorker(Path(td)/"packet.npz",head)
                try:
                    for old in prior:
                        i=old["index"];src=starts[i];token=f"{house}_{i}"
                        past=prior_walk(sim,ag,np.array(src["pos"]),src["yaw"])
                        assert len(past)==old["prior_steps"]
                        worker.packet_digests=[]
                        with np.load(OLD/"private_inputs"/f"hm_{token}.npz") as f:
                            r=play(sim,ag,src,past,f,token,views[src["oid"]],worker)
                        if key=="jepa":assert r==old["jepa"]
                        row=rows.setdefault(i,dict(index=i,house=house))
                        row[key]=r
                        row[key+"_input_hashes"]=list(worker.packet_digests)
                finally:worker.close()
    finally:sim.close()
    for r in rows.values():
        prefix=0
        for i in range(6):
            assert r["jepa_input_hashes"][i]==r["direct_input_hashes"][i]
            prefix+=1
            if r["jepa"]["actions"][i]!=r["direct"]["actions"][i]:break
        r["matching_inputs_before_policy_divergence"]=prefix
    write_once(HERE/f"private_heads_{house}.json",list(rows.values()))
    print(house,len(rows),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    main(int(sys.argv[1]))
