"""Read-only check of occupied-only transfer from a frozen live MOST geometry response."""
import argparse
import atexit
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from most_low_memory import MostLowExplorer
from vggt_low import GeometryTap


def check(port):
    from agents.nav_agent import NavAgent
    from mapping.client import MappingClient
    client=MappingClient(port=port,timeout=120)
    try:
        frames=client.get_frame_points(stride=8)
        rev=dict(client.last_frame_snapshot_revision)
    finally:
        client.close()
    class Snapshot:
        last_frame_snapshot_revision=rev
        calls=0
        def get_frame_points(self,stride):
            self.calls+=1
            return frames
        def get_state(self):return rev
        def get_captioned_frame_ids(self):return False,[]
    snapshot=Snapshot()
    os.environ["NAV_POSE_FREE"]="1"
    with patch("agents.mapping_agent.MappingClient",return_value=snapshot), patch(
            "agents.nav_agent.VLMDecisionClient.from_env",return_value=NS(enabled=False,set_trace_path=lambda path:None)):
        agent=NavAgent()
    atexit.unregister(agent._finalize)
    agent.decision_map_point_stride=8
    agent.episode_id="native-snapshot-check"
    explorer=MostLowExplorer()
    obs=NS(episode_id=agent.episode_id,step_count=rev["num_frames"])
    packet=dict(x=0.,z=0.,yaw=0.,depth=None)
    view=explorer.record_exploration(agent,obs,packet)["low_map"]
    grid=agent._frontier_grid
    world=view.world
    status=world.geometry_status
    occupied=len(world.occupied)
    for x,z in world.occupied:
        assert world.query(x*.10,z*.10)==2
    assert not world.cells
    assert world.query(100000.,100000.)==0
    calls=snapshot.calls
    second=explorer.record_exploration(agent,obs,packet)["low_map"]
    assert second.world is world and snapshot.calls==calls
    assert isinstance(agent.client,GeometryTap)
    agent.client.revision={}
    world.update_points(agent,agent.client)
    assert not world.occupied and world.geometry_status=="no_matched_snapshot"
    assert status in {"multi_view_low_hits","no_supported_hits","unsupported_floor_or_scale"}
    return dict(source="read-only live VGGT response + native pose-free NavAgent map reconstruction",
                mapper_keyframes=len({f["frame_id"] for f in frames}),floor_support=int(grid.floor_support),
                status=status,positive_low_cells=occupied,free_cells_from_rgb=0,
                extra_geometry_requests_on_reuse=snapshot.calls-calls,stale_snapshot_cleared=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--port",type=int,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    result=check(args.port)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
