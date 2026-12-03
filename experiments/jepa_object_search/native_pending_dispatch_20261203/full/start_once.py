"""Launch the frozen single paid episode independently of the caller's SSH session."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


if __name__=="__main__":
    os.umask(0o077)
    if not (HERE/"freeze.json").is_file():
        raise RuntimeError("Freeze and verify the full run before launch")
    with (HERE/"detached_launch.log").open("x") as log:
        child=subprocess.Popen([sys.executable,"-B",str(HERE/"launch.py"),"run"],cwd=HERE.parents[1],
               stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    with (HERE/"detached_process.json").open("x") as out:
        json.dump(dict(pid=child.pid,entry="full/launch.py",once=True),out)
    print(child.pid)
