# SPDX-License-Identifier: MPL-2.0
"""Compare the solid observer with a second unmodified, weight-free CPU call."""
import hashlib
import json
import os

wire = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected the unprivileged CPU probe")
    import engine
    import numpy as np
    import torch
    torch.set_num_threads(1)
    engine.configure(cpu=True)
    import importlib
    mod = importlib.import_module("comfy_extras.mesh3d.postprocess.remesh")

    eps = 131 / 16384
    half = 5 / 32
    triangles, sites = [], []
    for axis in range(3):
        for side in (-1, 1):
            def xyz(normal, u, v):
                point = [normal, u, v]
                return point[-axis:] + point[:-axis] if axis else point

            face = [xyz(side * half, a * half, b * half)
                    for a, b in ((-1,-1), (1,-1), (1,1), (-1,1))]
            triangles.extend([[face[j] for j in ids] for ids in ((0,1,2), (0,2,3))])
            for u in (-0.09375, 0., 0.09375):
                for v in (-0.09375, 0., 0.09375):
                    for offset in (-1,1):
                        sites.append(xyz(side * (half + eps * offset), u, v))

    triangles = torch.tensor(triangles, dtype=torch.float32)
    triangles = mod._split_long_triangles(triangles, 4 * eps)[0]
    shell = torch.tensor(sites, dtype=torch.float32)
    tree = mod._build_udf_tree(triangles)
    arguments = (shell, triangles, tree, eps, 20.)
    previous = (mod._solid_partition, mod._udf_exact, mod._kitchen_op, mod._min_cut)
    baseline = mod._solid_partition(*arguments)
    seen = {}

    def emit(name, value, dtype):
        if name in seen or value.device.type != "cpu" or str(value.dtype) != dtype:
            raise ValueError("Unexpected graph frame")
        seen[name] = value

    with solid_observer(emit):
        actual = mod._solid_partition(*arguments)
    if (len(seen) != 10
            or previous != (mod._solid_partition, mod._udf_exact, mod._kitchen_op, mod._min_cut)
            or any(not torch.equal(left, right) for left, right in zip(baseline, actual, strict=True))):
        raise ValueError("Observation changed the result or leaked a hook")
    points, cells, adjacent, labels, boundary = actual
    flags = seen["tet-flags"]
    if (not torch.equal(points.double(), seen["tet-sites"])
            or not torch.equal(cells.int(), seen["tet-cells-indices"])
            or not torch.equal(adjacent.int() + 1, seen["tet-neighbors-indices"])
            or not torch.equal(labels, flags[:, 2].bool())
            or not torch.equal(points, points.float().double())):
        raise ValueError("Unexpected tetrahedral frame")
    ordered = sorted(tuple(sorted(row)) + tuple(int(label) for label in tag[:3])
                     for row, tag in zip(cells.tolist(), flags.tolist(), strict=True))

    def digest(rows):
        return hashlib.sha256(np.asarray(rows, dtype="<u4").tobytes()).hexdigest()

    json.dump(dict(torch=str(torch.__version__), device=str(points.device),
                   observations=len(seen), sites=points.float().contiguous().numpy().view("<u4").tolist(),
                   cells=len(cells), shell=int(flags[:, 0].sum()), solid=int(labels.sum()),
                   free=len(seen["cut-terminals"]), boundary=len(boundary),
                   cells_sha256=digest([row[:4] for row in ordered]),
                   classified_sha256=digest(ordered)), wire, allow_nan=False)
    wire.flush()


run()
