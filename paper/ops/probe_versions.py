"""Verify active modules rather than assuming every visible package is imported."""
import importlib
import json
from pathlib import Path
import sys

expected = {
    "policy": {"python": "3.9.23", "habitat": "0.3.3", "habitat_sim": "0.3.3",
               "numpy": "1.26.4", "cv2": "4.11.0", "PIL": "11.3.0",
               "yaml": "6.0.3", "scipy": "1.13.1"},
    "mapping": {"python": "3.12.3", "numpy": "1.26.4", "cv2": "4.11.0", "PIL": "11.3.0",
                "yaml": "6.0.2", "scipy": "1.15.3", "torch": "2.8.0+cu128",
                "torchvision": "0.23.0+cu128", "transformers": "4.51.3", "open_clip": "3.3.0"}
}
expected["vision"] = dict(expected["mapping"], transformers="4.57.3")


def check(which):
    target = expected[which]
    found = {k:sys.version.split()[0] if k=="python" else str(importlib.import_module(k).__version__)
             for k in target}
    print(json.dumps({which:found},sort_keys=True))
    if found != target:
        raise RuntimeError("environment drift: "+which)
    return found


if __name__=="__main__":
    check(sys.argv[1])
