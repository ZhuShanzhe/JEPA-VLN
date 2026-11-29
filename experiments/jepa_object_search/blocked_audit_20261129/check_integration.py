"""Replay the existing physical host acceptance with the new navigation implementation."""
import json
import os
from pathlib import Path
from unittest.mock import patch

from navigation import BlockedNavigation
import check_host

HERE = Path(__file__).resolve().parent


def run():
    counts = []

    class CheckedNavigation(BlockedNavigation):
        def inspect(self, *args, **kwargs):
            result = super().inspect(*args, **kwargs)
            counts.append(dict(status=result["status"], low_counts=result["low_counts"]))
            return result

    with patch.object(check_host, "HERE", HERE), patch.object(check_host, "LowNavigation", CheckedNavigation):
        check_host.run()
    assert len(counts)==2
    (HERE/"integration.json").write_text(json.dumps(counts, indent=2)+"\n")


if __name__=="__main__":
    os.umask(0o077)
    run()
