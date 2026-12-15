"""Offline checks and optional reconstruction of a stopped Sol policy. No model imports."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, label):
    if not condition:
        raise SystemExit(f"Verification failed: {label}")


def read(folder, name):
    p = (folder / name).resolve()
    check(p.is_relative_to(folder.resolve()) and p.is_file(), name)
    return p.read_bytes()


def policy_bytes(source, case):
    number = str(int(case)).encode("ascii")
    return (source.replace(b"trial19", b"trial" + number)
                  .replace(b"case19_", b"case" + number + b"_")
                  .replace(b"\nCASE = 19\n", b"\nCASE = " + number + b"\n"))


def local_source(root, name):
    if name == "protocol800.json":
        return read(root, "campaign_sol_20261214/protocol.json")
    raw = read(root / "paper_20261213/release/policy", name)
    return raw.replace(b"trial58", b"trial19").replace(b"case58_", b"case19_")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, help="Authorized original project directory")
    parser.add_argument("--case", choices=["010", "013", "016", "019"])
    parser.add_argument("--export", type=Path, help="New, external directory for a verified policy")
    args = parser.parse_args()
    if args.export and not (args.project_root and args.case):
        parser.error("--export requires --case and --project-root")
    for row in read(HERE, "SOURCE.sha256").decode("utf-8").splitlines():
        digest, name = row.split("  ", 1)
        check(sha(read(HERE, name)) == digest, name)
    m = json.loads(read(HERE, "index.json"))
    for name, digest in m["transfer"].items():
        check(sha(read(HERE, name)) == digest, name)
    print(f"Verified {len(m['transfer'])} archived source files.")
    root = args.project_root
    if root:
        for name, digest in m["dependency_hashes"].items():
            check(sha(read(root, name)) == digest, name)
        print(f"Verified {len(m['dependency_hashes'])} original project dependencies.")
    for case, head in m["heads"].items():
        if args.case and case != args.case:
            continue
        hashes = {**m["fixed"], **head["case_specific_files"]}
        check(len(hashes) == 167 and set(hashes) == set(m["stage_files"] + m["local_only"]), case)
        data = {}
        for name in m["stage_files"]:
            raw = read(HERE / "stage", name)
            if name in head["case_specific_files"]:
                raw = policy_bytes(raw, case)
            data[name] = raw
        if root:
            for name in m["local_only"]:
                data[name] = local_source(root, name)
        for name, raw in data.items():
            check(sha(raw) == hashes[name], f"{case}/{name}")
        manifest = "".join(f"{h}  {k}\n" for k, h in sorted(hashes.items())).encode("utf-8")
        check(sha(manifest) == head["policy_sha256"], f"{case}/policy.sha256")
        print(f"{case}: {len(data)}/{len(hashes)} files verified from bytes, manifest {sha(manifest)}")
        if args.export:
            dst = args.export.resolve()
            check(not dst.is_relative_to(HERE.parent), "use a destination outside the checkout")
            check(len(data) == 167 and not dst.exists(), "new destination required")
            dst.mkdir(mode=0o700, parents=True, exist_ok=False)
            for name, raw in data.items():
                out = dst / name
                check(out.resolve().is_relative_to(dst), name)
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("xb") as stream:
                    stream.write(raw)
                if name.endswith(".sh"):
                    out.chmod(0o700)
            with (dst / "policy.sha256").open("xb") as stream:
                stream.write(manifest)
            print(f"Exported {case} policy only. No evaluation was started.")
    if not root:
        print(f"{len(m['local_only'])} local-only entries checked by manifest only. "
              "Use --project-root for a full byte check.")


if __name__ == "__main__":
    main()
