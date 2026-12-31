# SPDX-License-Identifier: MPL-2.0
"""Rootless container download stage. Read the signed-index pins in this context."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

hosts = ("https://archive.ubuntu.com/ubuntu/pool/", "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/")
packages = json.loads(Path("/opt/packages.json").read_text(encoding="utf-8"))
dest = Path("/tmp/debs")
dest.mkdir()
for row in sorted(packages, key=lambda package: package["url"]):
    if not row["url"].startswith(hosts):
        raise ValueError("Unexpected package origin")
    sha = hashlib.sha256()
    target = dest / (row["name"] + ".deb")
    request = Request(row["url"].replace("+", "%2B"), headers={"User-Agent": "TeamyMesh/0.1 (container package verification)"})
    with urlopen(request, timeout=45) as response, target.open("xb") as out:
        while block := response.read(1048576):
            sha.update(block)
            out.write(block)
            if out.tell() > row["size"]:
                raise ValueError("Unexpected length")
    if sha.hexdigest() != row["sha256"] or target.stat().st_size != row["size"]:
        raise ValueError("Package failed verification")
    print(row["name"], row["version"], flush=True)
