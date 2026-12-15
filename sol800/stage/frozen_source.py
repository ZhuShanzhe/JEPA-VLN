"""Adapter for an accepted many-object case outside the development panel."""
from pathlib import Path
from hashlib import sha256
import json

ROOT = Path(__file__).resolve().parent.parent
RT = ROOT / 'mapping_runtime'
CP = RT / 'batch/campaigns/native_20261115'
PANEL = ROOT / 'frontier_scenes/acceptance/most_many_category_attribute_frozen.jsonl'
PANEL_HASH = '48f0f21020b3038121efd48e4f6dc880e47d3d1420c3a54745b3b55301d5cd3d'
LOCK_HASH = '987088778722085c9b9836df741e090783798a61a2d586cdfae58c60d11e0dc4'


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def frozen_case(ordinal):
    lock = read(CP/'lock.json')
    assert digest(CP/'lock.json') == LOCK_HASH and lock['model'] == 'gpt-4o-2024-11-20'
    assert digest(PANEL) == lock['panel_sha256'] == PANEL_HASH
    assert 1 <= ordinal <= len(lock['episodes']) == 300
    item = lock['episodes'][ordinal - 1]
    eid = item['episode_id']
    row, = (r for r in map(json.loads, PANEL.read_bytes().splitlines()) if r['episode_id'] == eid)
    assert item == row
    return dict(item, ordinal=ordinal)
