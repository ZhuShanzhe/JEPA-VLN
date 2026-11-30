"""Check safety, task denominators and the exact frozen policy version used in the reports."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(name):
    return json.loads((HERE/name).read_text())


def main():
    old,aligned,control=map(read,("physics.json","mirror_rgb.json","translation.json"))
    assert old["n"]==aligned["starts"]==len(aligned["rows"])==6
    assert old["max_historical_prefix_error_m"]==aligned["original_max_prefix_error_m"]==0
    assert old["unique_start_images"]==old["unique_positions"]==aligned["independent_camera_poses"]==1
    for case in aligned["rows"]:
        assert case["actions"]==[2]*4 and not case["any_translation"] and not case["any_report_action"]
        assert case["callback_counts"]["returned_poses_after_selection"]==case["callback_counts"]["capture_checks"]==0
        decisions=[e for e in case["events"] if e["stage"]=="visual_yaw"]
        assert len(decisions)==4 and all(e["ok"] for e in decisions)
        assert case["events"][-1]["stage"]=="waypoint_verified" and case["events"][-1]["confirmed"]==4
        assert case["final"]==dict(credited_pixels=[939,0],missed_pixels=[0,0],turn_deg=120.)
    for case in control["rows"]:
        assert case["v1"]["discarded"] and case["v1"]["actual_translation_m"]==0
        assert case["v2"]["alignment_turns"]==1 and case["v2"]["actual_translation_m"]==.25
        assert case["v2"]["goal_position_error_m"]<.002
    assert [r["step"] for r in control["rows"]]==[14,18]
    expected=HERE.parent/"most_resume_align_20261130"/"align_agent.py"
    sha=hashlib.sha256(expected.read_bytes()).hexdigest()
    assert sha==aligned["host_sha256"]
    print(f"accepted: 6 historical pairs, 6 RGB branches, 2 translation control pairs; align_agent.py {sha}")


if __name__=="__main__":main()
