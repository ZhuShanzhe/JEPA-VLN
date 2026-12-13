"""Offline read-only checks for the local research archive. Never starts a navigator."""
import argparse
import hashlib
import json
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
ROOT = PAPER.parent
RELEASE = PAPER / "release"
MAN = PAPER / "manifests"
POLICY = "eea3e4f09537fc410e8169495d3d011b707656fca10be913af61c91a47f091f3"
SOURCE = ROOT / ("sol_geometry_support_" + POLICY[:12])
PANEL = "48f0f21020b3038121efd48e4f6dc880e47d3d1420c3a54745b3b55301d5cd3d"
NATIVE_LOCK = "987088778722085c9b9836df741e090783798a61a2d586cdfae58c60d11e0dc4"
CP = ROOT / "mapping_runtime/batch/campaigns/native_20261115"
LAUNCHER = ROOT / "mapping_runtime/harness/start_mapping.py"
ORIGINAL = RELEASE / "native_original/start_mapping.py"
SCENE = ROOT / "frontier_scenes"
RECEIPT = ROOT / "mapping_runtime/weights/verified_weights.json"
CLIP = ROOT.parent / "jepa_instance_bench_20261016/weights/clip_RN50_openai.safetensors"
CLIP_SHA = "da0baa37fb2211eee5729ab69ed587eb10d48f5b7076ceeed01552fc3d4cb4ee"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, what):
    if not ok:
        raise RuntimeError(str(what))


def digest(p):
    f = hashlib.sha256()
    with p.open("rb") as src:
        for chunk in iter(lambda: src.read(4*1024**2), b''):
            f.update(chunk)
    return f.hexdigest()


def data_path(name):
    if name == "@clip":
        return CLIP
    p = Path(name)
    require(not p.is_absolute() and '..' not in p.parts, "unsafe path")
    return ROOT / p


def policy_files(base=SOURCE):
    require(digest(base/"policy.sha256") == POLICY, "policy file-list mismatch")
    record = read(base/"release_live.json")
    rows = dict((name, h) for h, name in
                (s.split("  ", 1) for s in (base/"policy.sha256").read_text().splitlines()))
    require(record["policy_bundle"] == POLICY and record["sha256"] == rows and len(rows)==165,
            "policy receipt mismatch")
    require(record["model"] == "gpt-6.2-sol" and record["provider"] == "apiyi" and
            record["action_budget"] == 300 and record["panel"] == PANEL, "run protocol mismatch")
    for name,h in rows.items():
        p = base/name
        require(p.resolve().is_relative_to(base.resolve()) and not p.is_symlink(), "policy escape")
        require(digest(p) == h, "policy mismatch: " + name)
    return rows


def campaign():
    require(digest(CP/"lock.json") == NATIVE_LOCK, "campaign lock changed")
    d = read(CP/"lock.json")
    require(len(d["episodes"]) == len({x["episode_id"] for x in d["episodes"]}) == 300,
            "invalid campaign")
    require(d["panel_sha256"] == PANEL == digest(SCENE/"acceptance/most_many_category_attribute_frozen.jsonl"),
            "panel mismatch")
    require(d["weights_receipt_sha256"] == digest(RECEIPT), "weight receipt mismatch")
    return d


def live_dependencies(lock, strict):
    # Do not open local credentials. The baseline launcher's own checks still apply.
    checked = skipped = 0
    for name, h in lock["files"].items():
        p = Path(name)
        require(p.is_relative_to(ROOT), "unexpected external campaign path")
        if p.name.endswith(".env") or p.is_relative_to(ROOT/"private_runtime"):
            skipped += 1
            continue
        if p == LAUNCHER:
            require(digest(ORIGINAL) == h, "archived baseline launcher mismatch")
            if not strict:
                continue
        require(digest(p) == h, "native lock mismatch: " + str(p.relative_to(ROOT)))
        checked += 1
    return checked, skipped


def asset_files(lock):
    hroot = SCENE / 'hm3d_v02'
    hashes = SCENE / 'acceptance/hm3d_val_file_hashes.json'
    require(lock["files"][str(hashes)] == digest(hashes), "HM3D receipt changed")
    hm = read(hashes)
    require(hm.keys() == lock["scene_files"].keys(), "incomplete HM3D assets")
    for rel, sha in hm.items():
        yield "hm3d", (hroot/rel).relative_to(ROOT).as_posix(), sha, lock["scene_files"][rel][1]
    for label, record in read(RECEIPT).items():
        for n, v in record.get("files", {record["local"]: record}).items():
            yield label, (RECEIPT.parent/n).relative_to(ROOT).as_posix(), v["sha256"], v["bytes"]
    yield "CLIP-RN50", "@clip", CLIP_SHA, CLIP.stat().st_size


def verify(deep=False, native=False):
    require(PAPER.name=="paper_20261213" and ROOT.name=="jepa_object_search", "wrong local root")
    lock=campaign()
    rows = policy_files()
    require(rows == policy_files(RELEASE/"policy"), "policy archive mismatch")
    freeze = read(MAN/"freeze.json")
    require(freeze["policy"] == POLICY and freeze["native_lock"]==NATIVE_LOCK, "release mismatch")
    for name, h in freeze["checksums"].items():
        require(digest(data_path(name)) == h, "support file changed: " + name)
    for name, rel in freeze["links"].items():
        p = data_path(name)
        target = data_path(rel)
        require(p.is_symlink() and p.resolve(strict=True) == target.resolve(strict=True),
                "broken reference: " + name)
    require(freeze["dependencies"], "missing dependency inventory")
    for item in freeze["dependencies"]:
        path = data_path(item["name"])
        require(digest(path)==item["sha256"], "dependency changed: " + item["name"])
    expected = {n:(k,s,b) for k,n,s,b in asset_files(lock)}
    assets = read(MAN/"assets.json")
    require(set(expected) == set(assets), "asset index mismatch")
    for n, info in assets.items():
        path = data_path(n)
        st = path.stat()
        require((info["role"],info["sha256"],st.st_size) == expected[n], "wrong asset: " + n)
        if deep or [st.st_dev,st.st_ino,st.st_mtime_ns,st.st_ctime_ns] != info["fingerprint"]:
            require(digest(path) == info["sha256"], "asset hash mismatch: " + n)
    checked, skipped = live_dependencies(lock,native)
    return dict(verified=True, method="ours" if not native else "native_and_ours", policy=POLICY[:12],
                files=len(rows), dependencies=len(freeze["dependencies"]),links=len(freeze["links"]),
                native_static_files=checked, excluded_local_configuration=skipped,
                matches_original_launcher=digest(LAUNCHER)==lock["files"][str(LAUNCHER)],
                assets=len(assets), deep=deep, api_calls=0)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--deep",action="store_true",help="Rehash all large models and scene files")
    a.add_argument("--native",action="store_true",help="Also require the active baseline launcher to match its campaign")
    opts=a.parse_args()
    print(json.dumps(verify(deep=opts.deep,native=opts.native),sort_keys=True))
