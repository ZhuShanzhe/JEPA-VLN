"""Measure the native point-map interface during the mirror plan's four physical turns."""
import json
import argparse
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO=ROOT/"private_sources/MOST-Nav"
sys.path[:0]=[str(REPO),str(REPO/"agents"),str(ROOT/"most_live_revisit")]
from mapping.client import MappingClient
from mapping.scale_calibration import GpsScaleEstimator
from navigator import gravity_alignment,mount_compensated_cam_up
from sensor_bridge import project_native


def refresh(host,cli,step,estimator):
    frames=cli.get_frame_points(stride=6)
    if not frames:
        return False
    poses=np.stack([f["pose"] for f in frames])
    scale=estimator.update(poses,[f["frame_id"] for f in frames])
    if scale is None:
        return False
    host._last_frontier_step=step
    host._frontier_scale=scale
    host._frontier_server_revision=cli.last_frame_snapshot_revision
    host.align_R=gravity_alignment(poses,cam_up=mount_compensated_cam_up())
    return True


def evaluate(cli,visual_plan):
    assert not cli.get_state()["semantic"]["caption_enabled"]
    cli.set_episode("mirror_offline")
    frames=HERE/"private_rgb"
    images=sorted(frames.glob("past_*.png"))+sorted(frames.glob("current_*.png"))
    gps=json.loads((frames/"scale_input.json").read_text())
    assert len(gps)==len(images)==49
    estimator=GpsScaleEstimator()
    host=SimpleNamespace(episode_id="mirror_offline",client=cli,pose_free=False)
    node=SimpleNamespace(observation_ids=[])
    output=[]
    if visual_plan:
        sys.path.insert(0,str(ROOT/"most_resume_yaw_20261130"))
        from yaw_evidence import verify_yaw
    for i,(path,pos) in enumerate(zip(images,gps)):
        rgb=np.asarray(Image.open(path).convert("RGB"))
        info=cli.feed_frame(rgb)
        estimator.record(info.get("frame_id"),pos)
        if i<44:
            continue
        if visual_plan and i>44:
            if cli.get_state()["num_loop_closures"]!=start_epoch:
                output.append(dict(turn=i-44,reason="native_epoch_changed"))
                break
            check=verify_yaw(previous,rgb,2)
            output.append(dict(turn=i-44,reason=check["reason"],accepted=check["ok"]))
            if not check["ok"]: break
            previous=rgb
            continue
        obs=SimpleNamespace(episode_id=host.episode_id,step_count=i,rgb=rgb)
        host._last_feed_info=info
        packet=None
        reason="scale_or_map_unavailable"
        if refresh(host,cli,i,estimator):
            packet,reason=project_native(host,obs,node)
        before=reason
        if packet is None:
            fid=info.get("frame_id") if info.get("is_keyframe") else None
            if fid is None:
                fid=cli.capture_keyframe(rgb).get("frame_id")
            assert fid is not None
            estimator.record(fid,pos)
            cli.flush_map()
            assert cli.wait_idle(timeout=30)
            if refresh(host,cli,i,estimator):
                packet,reason=project_native(host,obs,node,mapped_current_id=fid)
        item=dict(turn=i-44,before_capture=before,after=reason)
        if packet:
            mx,my,yaw=packet["map_pose"]
            scale=packet["scale"]
            if i==44:
                origin=mx,my,yaw,scale
            if output and "absolute_heading_error_deg" not in output[0]:
                item["relative_pose_unavailable"]=True
            else:
                ox,oy,oh,oscale=origin
                item["absolute_heading_error_deg"]=round(abs(math.degrees(math.remainder(yaw-oh-math.radians(30*(i-44)),2*math.pi))),3)
                item["apparent_motion_m"]=round(math.hypot(mx-ox,my-oy)*oscale,4)
            item["observed_fraction"]=round(packet["coverage"],4)
        output.append(item)
        if visual_plan and i==44:
            assert packet is not None
            start_epoch=packet["map_revision"]["num_loop_closures"]
            previous=rgb
    result={"scope":"separate native VGGT geometry replay of the 44-action RGB prefix and four-left branch; standard GPS used for metric scale only; no caption, policy or scoring calls","visual_plan":visual_plan,"measurements":output}
    file="visual_map_replay.json" if visual_plan else "geometry_replay.json"
    (HERE/file).write_text(json.dumps(result,indent=2)+"\n")
    print(output,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--visual-plan",action="store_true")
    opts=parser.parse_args()
    with tempfile.TemporaryDirectory(dir=HERE,prefix="private_mapper_") as directory:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        cli=MappingClient(host="127.0.0.1",port=port,timeout=90)
        d=Path(directory)
        python=ROOT/"mapping_runtime/env/bin/python"
        command=[str(python),"-Bu",str(ROOT/"mapping_runtime/harness/start_mapping.py"),"--host","127.0.0.1","--port",str(port),"--no-semantic","--keyframe-dir",str(d/"frames"),"--diag-dir",str(d/"diag")]
        with (HERE/"geometry_mapper.log").open("a") as log:
            server=subprocess.Popen(command,env=dict(os.environ,NAV_SAM_ENABLED="0",VGGT_ALLOW_DOWNLOAD="0",
                HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1"),stdout=log,stderr=subprocess.STDOUT,cwd=REPO)
            try:
                for _ in range(90):
                    if server.poll() is not None:raise RuntimeError("Private geometry mapper exited. See geometry_mapper.log")
                    try:
                        cli.ping()
                        break
                    except OSError:
                        time.sleep(1)
                else:raise RuntimeError("Geometry mapper not ready")
                evaluate(cli,opts.visual_plan)
            finally:
                cli.close()
                server.terminate()
                server.wait(timeout=30)


if __name__=="__main__":
    main()
