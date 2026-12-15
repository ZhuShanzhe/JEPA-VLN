"""Fail the test if the previous learned material classifier or its parameters are opened."""
from pathlib import Path
import sys


def install_guard():
    state={'denied':0}

    def guard(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes)):
            return
        filename=args[0].decode(errors='replace') if isinstance(args[0],bytes) else args[0]
        name=Path(filename).name
        if (name in ('color_head.json','learned_color_head.py','verified_prefix.npz','verified_prefix.json')
                or name.startswith('learned_color_head.cpython-')):
            state['denied']+=1
            raise RuntimeError('Learned color adjudication is disallowed in this run')

    assert not any('learned_shade' in name or name=='learned_color_head' for name in sys.modules)
    sys.addaudithook(guard)
    return state
