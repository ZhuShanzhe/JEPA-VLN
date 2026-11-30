"""Add a bounded coverage decision only to a native, active exploration path follower."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"most_resume_align_20261130"))
from align_agent import AlignedRevisitAgent
from camera_coverage import CoverageMemory,TURN


def before_command(follower,command,scale):
    """Invert the original follower's already-applied dead reckoning; never undo physical motion."""
    x,y,h=follower.x*scale,follower.y*scale,follower.yaw
    if command==1:x-=.25*math.cos(h);y-=.25*math.sin(h)
    elif command==2:h-=TURN
    elif command==3:h+=TURN
    return x,y,h


class CameraCoverageAgent(AlignedRevisitAgent):
    def __init__(self):
        super().__init__()
        self._init_camera()

    def _nav_reset_state(self):
        super()._nav_reset_state()
        if hasattr(self,"_camera"):self._init_camera()

    def _init_camera(self):
        self._camera=CoverageMemory()
        self._camera_action_at=None

    def _camera_event(self,obs,decision,native,chosen):
        self._camera.counts[decision]+=1
        log=Path(self.output_dir)/"camera_coverage.jsonl"
        with log.open("a") as out:
            out.write(json.dumps(dict(step=int(obs.step_count),reason=decision,original=native,chosen=chosen,
                                      peeks=self._camera.total_peeks))+"\n")

    def _camera_contract(self,obs):
        grid=getattr(self,"_frontier_grid",None)
        revision=getattr(self,"_frontier_server_revision",None)
        if grid is None or not isinstance(revision,dict) or revision.get("num_loop_closures") is None:return None
        scale=self._metric_scale_value()
        if not scale or not np.isfinite(scale) or scale<=0 or not np.isclose(grid.unit_per_m*scale,1.,rtol=.001):return None
        floor=float(getattr(grid,"floor_z",float("nan")))*scale
        if not math.isfinite(floor):return None
        # Bounded native mapper metadata read; no keyframe insertion or model request.
        try:state=self.client.get_state()
        except (ConnectionError,TimeoutError,OSError):return None
        epoch=state.get("num_loop_closures") if isinstance(state,dict) else None
        if epoch is None or epoch!=revision["num_loop_closures"]:return None
        self._camera.bind(obs.episode_id,epoch,scale,floor,int(obs.step_count))
        return grid,scale

    def _camera_allowed(self):
        return (self.mode=="explore" and getattr(self,"target_instance_id",None) is None
                and getattr(self,"target_candidate_id",None) is None and getattr(self,"_lease",None) is None
                and not self._scanning and not self._adjusting and not self._last_motion_failed
                and not self._adjust_pitch_steps and not self._explore_recovery_queue
                and not self._explore_recovery_stage)

    def _handle_scan(self,observation):
        # An explicitly requested native panorama always runs in full. Memorize a frame
        # only when its genuine native pose is available within one frame of the image.
        if self.mode=="explore" and not self._adjust_pitch_steps and not self._last_motion_failed:
            frame=self._last_feed_info.get("frame_id")
            context=self._camera_contract(observation) if frame is not None else None
            if context is not None and self.align_R is not None:
                try:poses,ids=self.client.get_all_poses()
                except (ConnectionError,TimeoutError,OSError):poses,ids=None,None
                if poses is not None and ids is not None and len(ids):
                    n=int(np.argmax(ids));fid=int(np.asarray(ids)[n])
                    if 0<=frame-fid<=1:
                        grid,scale=context
                        pose=self._dead_reckon_snapshot_pose(poses[n],fid,scale=scale)
                        if pose is not None and np.isfinite(pose).all():
                            self._camera.observe(observation.step_count,(pose[0]*scale,pose[1]*scale,pose[2]),
                                                 observation.rgb,grid,scale)
        return super()._handle_scan(observation)

    def _explore_follow(self,observation):
        fl=self._explore_follower
        if fl is None or not self._camera_allowed():return super()._explore_follow(observation)
        call=(observation.episode_id,int(observation.step_count),fl)
        if self._camera_action_at and self._camera_action_at[0]==call:return self._camera_action_at[1]
        native=super()._explore_follow(observation)
        if native not in (1,2,3) or self._explore_follower is not fl or not fl.path:return native
        current=self._last_feed_info.get("frame_id")
        if current is None or fl.anchor_frame<0 or not 0<=int(current)-fl.anchor_frame<=3:return native
        ctx=self._camera_contract(observation)
        if ctx is None:return native
        grid,scale=ctx
        if not np.isclose(fl.scale,scale,rtol=.001):return native
        pose=before_command(fl,native,scale)
        if not np.isfinite(pose).all():return native
        step=int(observation.step_count)
        self._camera.observe(step,pose,observation.rgb,grid,scale)
        selected,reason=self._camera.choose(step,pose,native,int(observation.max_steps)-step,
                                           np.asarray(fl.path)[:,:2]*scale,grid,scale)
        if selected!=native:
            # The chosen extra action is always a legal yaw. The original follower
            # still owns the path, its next waypoint, re-anchoring and collision handling.
            fl.undo_dead_reckon(native)
            fl.dead_reckon(selected)
        self._camera_action_at=(call,selected)
        self._camera_event(observation,reason,native,selected)
        return selected
