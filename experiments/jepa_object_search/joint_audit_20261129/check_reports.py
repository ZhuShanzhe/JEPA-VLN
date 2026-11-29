"""Replay the frozen verifier for the seven focus cases and the previous successes that regressed."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"failure_scope_20261129"))
import check_frames

NEW = ROOT/"joint_eval_20261129/private/joint"
OLD = ROOT/"blocked_eval_20261129/private/frozen"
read = check_frames.read
tasks = check_frames.tasks


def groups():
    seven = read(ROOT/"joint_eval_20261129/private/prespecified.json")
    result = {str(key): "seven" for key in seven}
    for path in OLD.glob("*/*/*/score.json"):
        rel = path.relative_to(OLD)
        if read(path)["outcome"]=="correct" and read(NEW/rel)["outcome"]!="correct":
            result[str(rel.parent)] = "lost"
    assert Counter(result.values()) == {"seven":7, "lost":6}
    return result


def summaries():
    result = defaultdict(Counter)
    for key, group in groups().items():
        score = read(NEW/key/"score.json")
        details = read(HERE/"private_frames"/(key+".json"))
        stage = ("no qualifying size" if not details.get("area_frames")
                 else "no passing box" if not details.get("qualified_frames")
                 else "passing box available")
        result[group][score["outcome"]+" / "+stage] += 1
    (HERE/"report_checks.json").write_text(json.dumps(result,indent=2)+"\n")


def run(suite,index):
    keep = groups()
    def selected(s,i):
        house, items = tasks(s,i)
        return house,[item for item in items if f"{s}/{house}/{item[0]}" in keep]
    def receipt(path):
        return read(NEW/path.relative_to(OLD) if path.is_relative_to(OLD) else path)
    with patch.object(check_frames,"HERE",HERE), patch.object(check_frames,"tasks",selected), patch.object(check_frames,"read",receipt):
        with check_frames.threadpool_limits(limits=1):
            check_frames.run(suite,index)


if __name__=="__main__":
    os.umask(0o077)
    check_frames.torch.set_num_threads(1)
    if len(sys.argv)==1:
        summaries()
    else:
        run(sys.argv[1],int(sys.argv[2]))
