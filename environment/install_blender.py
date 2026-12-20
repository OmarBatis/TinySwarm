#!/usr/bin/env python3
"""Install the pinned Linux x86_64 Blender binary without replacing system Blender.

The archive checksum below was read from Blender's official 4.3.2 manifest.
Use --check-manifest to verify that reference without downloading the archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
from urllib.request import Request, urlopen

VERSION = "4.3.2"
ARCHIVE = f"blender-{VERSION}-linux-x64.tar.xz"
BASE_URL = "https://download.blender.org/release/Blender4.3/"
SHA256 = "4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6"
REPO = Path(__file__).resolve().parents[1]


def fetch(url):
    return urlopen(Request(url, headers={"User-Agent": "TinySwarm-environment/1.0"}), timeout=60)


def check_official_manifest():
    with fetch(BASE_URL + f"blender-{VERSION}.sha256") as response:
        manifest = response.read(65536).decode("utf-8")
    matching = [line.split() for line in manifest.splitlines()
                if len(line.split()) == 2 and line.split()[1].lstrip("*") == ARCHIVE]
    if len(matching) != 1 or matching[0][0].lower() != SHA256:
        raise RuntimeError("The official Blender manifest does not match the pinned archive checksum.")
    print(f"Official Blender {VERSION} manifest matches the pinned Linux x64 archive.")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=REPO / ".tools" / f"blender-{VERSION}")
    parser.add_argument("--archive", type=Path, help="Use an already downloaded official archive; still checks SHA256.")
    parser.add_argument("--check-manifest", action="store_true", help="Check the official checksum manifest and exit.")
    args = parser.parse_args()
    if args.check_manifest:
        check_official_manifest()
        return
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise SystemExit("This installer supports Linux x86_64, including Ubuntu 24.04 on WSL2. Use the official Blender installer on other platforms.")
    destination = args.destination.expanduser().resolve()
    receipt_path = destination / "tinyswarm_install.json"
    if destination.exists():
        if receipt_path.exists() and (destination / "blender").is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get("archive_sha256") == SHA256:
                print(f"Pinned Blender is already installed: {destination / 'blender'}")
                return
        raise SystemExit(f"Destination already exists without the expected install receipt: {destination}. Choose an empty --destination.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tinyswarm-blender-", dir=destination.parent) as work:
        work = Path(work)
        if args.archive:
            archive = args.archive.expanduser().resolve()
            if not archive.is_file():
                raise SystemExit(f"Archive was not found: {archive}")
        else:
            archive = work / ARCHIVE
            print(f"Downloading Blender {VERSION} (about 369 MB) from download.blender.org ...", flush=True)
            with fetch(BASE_URL + ARCHIVE) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
        if digest(archive) != SHA256:
            raise RuntimeError("Blender archive checksum mismatch; nothing was installed.")
        print("Archive SHA256 verified. Extracting ...", flush=True)
        with tarfile.open(archive, "r:xz") as bundle:
            bundle.extractall(work, filter="data")
        extracted = work / ARCHIVE.removesuffix(".tar.xz")
        if not (extracted / "blender").is_file():
            raise RuntimeError("The verified archive did not contain the expected executable.")
        os.replace(extracted, destination)
        receipt_path.write_text(json.dumps({
            "version": VERSION,
            "archive_name": ARCHIVE,
            "archive_url": BASE_URL + ARCHIVE,
            "archive_sha256": SHA256,
            "checksum_source": BASE_URL + f"blender-{VERSION}.sha256",
        }, indent=2) + "\n")
    print(f"Installed: {destination / 'blender'}")


if __name__ == "__main__":
    main()
