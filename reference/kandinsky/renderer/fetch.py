# SPDX-License-Identifier: MPL-2.0
"""Fetch pinned public binary archives as an unprivileged user in Podman."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


origins = ("https://archive.ubuntu.com/ubuntu/pool/main/", "https://download.blender.org/release/Blender4.1/")
dest = Path("/tmp/archives")
dest.mkdir()
for item in json.loads(Path("/opt/libraries.json").read_text(encoding="utf-8")):
    if not item["url"].startswith(origins):
        raise ValueError("Unsupported archive origin")
    name = "blender.tar.xz" if item["name"] == "blender" else item["name"] + ".deb"
    request = Request(item["url"].replace("+", "%2B"), headers={"User-Agent": "TeamyMesh/0.1"})
    digest = hashlib.sha256()
    with urlopen(request, timeout=60) as stream, (dest / name).open("xb") as output:
        if not stream.url.startswith(origins):
            raise ValueError("Unexpected archive redirect")
        while part := stream.read(1024 * 1024):
            digest.update(part)
            output.write(part)
            if output.tell() > item["size"]:
                raise ValueError("Oversized archive")
        if output.tell() != item["size"] or digest.hexdigest() != item["sha256"]:
            raise ValueError("Archive mismatch for " + name)
    print(name, item["version"], flush=True)
