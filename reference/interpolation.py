# SPDX-License-Identifier: MPL-2.0
"""Small, synthetic material reference. Run only in the pinned offline image."""
import importlib.util
import json
import os
from pathlib import Path


if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
    raise RuntimeError("Use the isolated CPU probe")

import torch

if torch.__version__ != "2.11.0+cu128":
    raise RuntimeError("Unexpected reference version")

path = Path("/opt/lib/voyager/_vendor/turbo_export/sample.py")
spec = importlib.util.spec_from_file_location("export_sampler", path)
sampler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sampler)

# Two disjoint blocks in the exported Y-up frame. One has three missing
# neighbors. Assign deliberately different values in each material channel.
coords = []
for (x, y, z), flags in [((48, 112, 943), 255), ((78, 158, 945), 173)]:
    for index in range(8):
        if flags & (1 << index):
            coords.append((x + (index & 1), y + (index >> 2), z - ((index >> 1) & 1)))
values = [[((3 * i + 5 * c + i * c) % 17) / 16 for c in range(5)]
          for i in range(len(coords))]
queries = []
for x, y, z in [(48, 112, 943), (78, 158, 945)]:
    for dx, dy, dz in [(0.5, 0.5, 0.5), (1, 1, 0), (1.25, 0.5, -0.75), (0.01, 0.1, 0.1),
                       (0.67, 1.19, -0.27), (0.75, 1.25, -0.25), (-2.0, 1.0, 0),
                       (3.5, 1.5, 0.5), (4.5, 1.5, 0.5), (-0.5, 2.1, 0.6),
                       (1.75, 1.5, -1.25), (0.5, 1.5, -0.5), (1.5, 0.5, 0.5)]:
        queries.append((x + dx, y + dy, z + dz))

with torch.inference_mode():
    volume = sampler.SparseVolume(torch.tensor(coords), torch.tensor(values), (1024,) * 3)
    points = torch.tensor(queries, dtype=torch.float32)
    channels = volume.trilinear(points)
    if channels.shape != (26, 5) or not channels.isfinite().all():
        raise ValueError("Invalid interpolation result")
    print(json.dumps(torch.cat([points, channels], 1).tolist(), allow_nan=False, indent=1))
