"""Rebuild independent snapshots from archive RGB with a private, offline native mapper."""
import json,os,socket,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=ROOT/"private_sources/MOST-Nav"
sys.path[:0]=[str(REPO),str(REPO/"agents"),str(ROOT/"most_live_behavior")]
from audit import PANEL,RT,CAMPAIGN,read,lines
from mapping.client import MappingClient
from mapping.scale_calibration import GpsScaleEstimator
import navigator as nav

def collect(cli):
    row=next(r for r in read(PANEL)["rows"] if r["ordinal"]==21)
    eid=row["episode_id"]
    receipt=read(CAMPAIGN/"accepted/second"/(eid+".json"))
    result=Path(receipt["result"])
    doc=read(result); ep=doc["episodes"][0]
    agent=result.parent/"agent"
    trace=lines(agent/"action_trace.jsonl")
    traj=np.load(next(agent.glob("traj_*.npz")),allow_pickle=False)
    assert not bool(traj["pose_free"])
    diag=RT/"runs"/receipt["evidence"]["server_run"]/"mapping/diagnostics"
    caps=lines(diag/(eid+"_frame_captions.jsonl"))
    keyframes={r["frame_id"] for r in caps if r["event"]=="frame_saved" and r["is_keyframe"]}
    captions={r["frame_id"]:r["t"] for r in caps if r["event"]=="caption_result" and r.get("status")=="completed"}
    cli.set_episode("archived_mirror")
    assert not cli.get_state()["semantic"]["caption_enabled"]
    mapping={}
    estimator=GpsScaleEstimator()
    images=diag/(eid+"_frames")
    summary={}
    align=None
    for row in trace:
        t=row["step"];orig=row["mapping_frame_id"]
        path=images/("rgb_%06d.jpg"%orig) if orig is not None else None
        if orig in keyframes and orig not in mapping and path and path.exists():
            token=cli.capture_keyframe(np.asarray(Image.open(path).convert("RGB")))
            fid=token["frame_id"]
            mapping[orig]=fid
            # Recorded position reproduces the native, non-pose-free GPS scale interface only.
            estimator.record(fid,ep["paper"]["steps"][t]["position_before"])
            assert cli.wait_idle(timeout=90)
        if t not in (125,150,261):continue
        cli.flush_map()
        assert cli.wait_idle(timeout=120)
        frames=cli.get_frame_points(stride=3)
        lookup={int(f["frame_id"]):f["pose"] for f in frames}
        ids=np.array(sorted(lookup))
        poses=np.stack([lookup[int(i)] for i in ids])
        scale=estimator.update(poses,ids)
        assert scale is not None
        if align is None:align=nav.gravity_alignment(poses,cam_up=nav.mount_compensated_cam_up())
        grid=nav.OccupancyGrid.from_frame_points(frames,align,unit_per_m=1./scale)
        assert grid is not None
        # Use closed archived caption records only if actually available by this step.
        inspected=[mapping[k] for k,when in captions.items() if k in mapping and when<=row["t"]]
        grid.update_semantic_coverage(frames,inspected,align,max_range_m=4.,close_range_m=2.,min_views=2,min_view_angle_deg=25.,min_view_baseline_m=.5)
        recent=max(mapping,key=mapping.get)
        recent_step=max(r["step"] for r in trace[:t+1] if r["mapping_frame_id"]==recent)
        xyh=nav.pose_to_yaw_2d(poses[np.argmax(ids)],align)
        x,y,yaw=xyh
        for s in ep["paper"]["steps"][recent_step:t]:
            if s["action"]==1:
                x+=.25*np.cos(yaw)/scale;y+=.25*np.sin(yaw)/scale
            elif s["action"]==2:yaw+=np.pi/6
            elif s["action"]==3:yaw-=np.pi/6
        np.savez_compressed(HERE/"private"/f"snapshot_{t}.npz",free=grid.free,obstacle=grid.obstacle,
            traversed=grid.traversed,raw_obstacle=grid.raw_obstacle,
            geometry=grid.geometry_observed,inspected=grid.semantic_inspected,scale=scale,res=grid.res,
            origin=grid.origin,pose=np.array([x,y,yaw]),floor=grid.floor_z,pose_anchor=recent_step)
        summary[t]=dict(loaded_keyframes=len(mapping),mapped_frames=len(ids),captioned_keyframes=len(inspected),
                        steps_since_pose_anchor=t-recent_step,uninspected_area_m2=round(float(np.count_nonzero(grid.free&~grid.semantic_inspected)*(scale*grid.res)**2),3))
        print(summary[t],flush=True)
    (HERE/"reconstruction_counts.json").write_text(json.dumps(summary,indent=2)+"\n")
if __name__=="__main__":
    os.umask(0o077)
    (HERE/"private").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HERE/"private") as d,socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1];sock.close()
        cli=MappingClient(host="127.0.0.1",port=port,timeout=130)
        with (HERE/"private/mapper.log").open("a") as log:
            server=subprocess.Popen([str(ROOT/"mapping_runtime/env/bin/python"),"-Bu",str(ROOT/"mapping_runtime/harness/start_mapping.py"),
              "--host","127.0.0.1","--port",str(port),"--no-semantic","--keyframe-dir",d+"/kf","--diag-dir",d+"/diag"],
              stdout=log,stderr=subprocess.STDOUT,cwd=REPO,env=dict(os.environ,NAV_SAM_ENABLED="0",VGGT_ALLOW_DOWNLOAD="0",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1"))
            try:
                for _ in range(100):
                    if server.poll() is not None:raise RuntimeError("mapper exited")
                    try:cli.ping();break
                    except OSError:time.sleep(1)
                else:raise RuntimeError("mapper timeout")
                collect(cli)
            finally:
                cli.close()
                server.terminate();server.wait(timeout=40)
