"""Verify the archived published artifact set using the original bytes of superseded files."""
import hashlib
from pathlib import Path


def main():
    directory=Path(__file__).resolve().parent.parent/"explore_continue_20261130"
    previous_names={
        "evidence_continue_agent.py":"archived_evidence_continue_agent.py",
        "check_integration.py":"archived_check_integration_source.py",
        "README.md":"README_prior.md"
    }
    verified=0
    for row in (directory/"freeze.sha256").read_text().splitlines():
        sha,name=row.split("  ",1)
        path=directory/previous_names.get(name,name)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,name
        verified+=1
    print("Historical files verified:",verified)


if __name__=="__main__":main()
