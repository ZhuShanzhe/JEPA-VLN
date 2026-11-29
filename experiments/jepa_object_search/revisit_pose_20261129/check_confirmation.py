"""Replay the same verifier and grade its boxes in the prespecified seven regression cases."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"failure_scope_20261129"))
import check_frames as replay

read=replay.read
ids=read(ROOT/"joint_eval_20261129/private/prespecified.json")
old_folder=ROOT/"blocked_eval_20261129/private/frozen"
new_folder=HERE/"private/joint"
original_tasks=replay.tasks


def run(suite,index):
    def selected(s,i):
        house,items=original_tasks(s,i)
        return house,[item for item in items if f"{s}/{house}/{item[0]}" in ids]
    def receipts(path):
        return read(new_folder/path.relative_to(old_folder) if path.is_relative_to(old_folder) else path)
    with patch.object(replay,"HERE",HERE),patch.object(replay,"tasks",selected),patch.object(replay,"read",receipts):
        replay.run(suite,index)


if __name__=="__main__":
    os.umask(0o077)
    replay.torch.set_num_threads(1)
    if len(sys.argv)>1:
        run(sys.argv[1],int(sys.argv[2]))
    else:
        stages=Counter()
        for key,kind in ids.items():
            frame=read(HERE/"private_frames"/(key+".json"))
            status=read(new_folder/key/"score.json")["outcome"]
            stage=("adequate_box" if frame.get("qualified_frames") else "inaccurate_box" if frame.get("proposed_frames")
                   else "missing_box" if frame.get("area_frames") else "not_visible")
            stages[f"{kind}/{stage}/{status}"]+=1
        (HERE/"confirmation.json").write_text(json.dumps(stages,indent=2)+"\n")
