"""Fetch pinned upstream sources and checksum-verified pretrained parameters."""

import argparse
import json
from pathlib import Path
import subprocess

from common import ASSETS, ROOT, UPSTREAM, sha256, verified_asset

ASSET_MAP = json.loads((ROOT / "configs/assets.json").read_text())
SOURCES = {
    "py-meanflow": ("https://github.com/Gsunshine/py-meanflow.git", "1f6d72d94247c8fdeb89489acca1a8007a6baf6c"),
    "alphaflow": ("https://github.com/snap-research/alphaflow.git", "b0fef77d8bf16ac4257080c55542b3f6205a8d82"),
}
GROUPS = {
    "cifar": (("authors_cifar",), ("py-meanflow",)),
    "l2": (("zhu_l2", "zhu_vae_config", "zhu_vae", "adm_reference"), ()),
    "xl2": (("snap_xl2", "snap_vae", "adm_reference"), ("alphaflow",)),
    "b2": (("zhu_b2", "zhu_vae_config", "zhu_vae", "adm_reference"), ()),
}


def git_source(root, name):
    url, revision = SOURCES[name]
    path = root / name
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", url, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", revision], check=True)
    found = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if found != revision:
        raise ValueError(f"Expected {name} revision {revision}, got {found} at {path}")


def fetch(root, name):
    record = ASSET_MAP[name]
    target = root / record["file"]
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".download")
        if not partial.exists() or sha256(partial) != record["sha256"]:
            if "drive_id" in record:
                subprocess.run(["gdown", record["drive_id"], "-O", str(partial), "--continue"], check=True)
            else:
                subprocess.run(["curl", "-fL", "--retry", "3", "-C", "-", record["url"], "-o", str(partial)],
                               check=True)
        if sha256(partial) != record["sha256"]:
            raise ValueError(f"Checksum mismatch at {partial}. Replace it with a fresh upstream download.")
        partial.replace(target)
    print(f"Verified {verified_asset(name, root)}", flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("groups", nargs="+", choices=sorted(ASSET_MAP.keys() | GROUPS.keys() | SOURCES.keys()))
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    args = parser.parse_args()
    for group in args.groups:
        files, repos = GROUPS.get(group, ((group,), ()) if group in ASSET_MAP else ((), (group,)))
        for repo in repos:
            git_source(args.upstream, repo)
        for file in files:
            fetch(args.assets, file)


if __name__ == "__main__":
    main()
