"""Offline project checks, with no navigation, service calls or credentials."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
import unittest

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / 'evaluation'))
import inventory


def require(value, reason):
    if not value:
        raise ValueError(reason)


def audit():
    cfg = json.loads((PAPER / 'configs/frozen.json').read_text(encoding='utf-8'))
    require((cfg['policy_sha256'], cfg['panel_sha256'], cfg['native_lock_sha256'], cfg['system']) ==
            (inventory.BUNDLE, inventory.PANEL, inventory.LOCK, inventory.MODEL), 'unexpected release')
    skipped = cfg['freeze_inventory']
    n = sum(cfg['conditions'].values())
    require(n == 300 and sum(skipped[k] for k in ('native_accepted','native_unattempted','native_quarantined')) == n,
            'unaccounted native episodes')
    require(skipped['archived_development'] + skipped['eligible'] + skipped['awaiting_native'] == n,
            'unaccounted system episodes')
    with (PAPER / 'results/development.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len({r['task'] for r in rows}) == skipped['archived_development'], 'development scope')
    require(set(map(int, (r['ordinal'] for r in rows))) == set(inventory.DEVELOPMENT), 'development selection changed')
    for row in rows:
        for arm in ('native','dev'):
            tp, fp, dup, steps = [int(row[arm+'_'+k]) for k in ('tp','fp','repeat','steps')]
            require(0 <= tp <= int(row['required']) and 0 <= dup <= fp and 0 < steps <= cfg['max_steps'],
                    'invalid official counts')
    allow = {}
    for line in (PAPER / 'configs/source.sha256').read_text('utf-8').splitlines():
        digest, name = line.split('  ', 1)
        f = PAPER / name
        require(name not in allow and f.resolve() == f and f.is_relative_to(PAPER), 'ambiguous source')
        raw = f.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, 'checksum mismatch '+name)
        if f.suffix == '.py':
            ast.parse(raw)
        allow[name] = digest
    for part in ['src','training','tests','evaluation','ops']:
        for f in (PAPER / part).rglob('*.py'):
            require(f.relative_to(PAPER).as_posix() in allow, 'unlisted source '+str(f))
    print(f'Verified {len(allow)} files, {n} frozen episodes, {len(rows)} development records.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--components', action='store_true')
    args = parser.parse_args()
    audit()
    sys.path[:0] = [str(PAPER/'src'/n) for n in ('geometry','planning','identity')]
    tests = ['test_inventory']
    if args.components:
        tests += ['test_trail_guard', 'test_surface_support']
    result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(tests))
    sys.exit(not result.wasSuccessful())
