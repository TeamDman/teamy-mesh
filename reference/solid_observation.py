# SPDX-License-Identifier: MPL-2.0
# Observe only the pinned caddy's solid partition, in the weight-free replay.
# Save the original graph before any in-place updates. Extra work is CPU-only.
def solid_observer(emit):
    import contextlib
    import importlib
    import torch
    mod = importlib.import_module("comfy_extras.mesh3d.postprocess.remesh")
    original = mod._solid_partition
    udf, cut, kitchen = mod._udf_exact, mod._min_cut, mod._kitchen_op
    data = {}
    distances = []

    def cpu(tensor):
        return tensor.detach().to(device="cpu", copy=True)

    def observe_udf(*args, **kw):
        result = udf(*args, **kw)
        if "closest" not in data:
            data["closest"] = cpu(result[1])
        else:
            distances.append(cpu(result[0]))
        return result

    def observe_op(name, tensor):
        op = kitchen(name, tensor)
        if name == "delaunay3d":
            data["count"] = int(tensor.shape[0])
            data["native"] = op is not None
        return op

    def solve(nbr, capacity, source, sink, *args, **kw):
        if "neighbors" in data:
            raise ValueError("Unexpected extra graph")
        data["neighbors"] = cpu(nbr).int() + 1
        data["capacity"] = cpu(capacity)
        terminals = cpu(source), cpu(sink)
        solution = cut(nbr, capacity, source, sink, *args, **kw)
        data["terminals"] = torch.stack((*terminals, cpu(solution).float()), 1)
        return solution

    def observe(shell_v, tri_verts, tree, eps, fill):
        if data:
            raise ValueError("Unexpected extra partition")
        data["shell"] = cpu(shell_v)
        mod._udf_exact, mod._min_cut, mod._kitchen_op = observe_udf, solve, observe_op
        try:
            result = original(shell_v, tri_verts, tree, eps, fill)
        finally:
            mod._udf_exact, mod._min_cut, mod._kitchen_op = udf, cut, kitchen
        pts, tets, nbr, solid = [cpu(v) for v in result[:4]]
        n = data["count"]
        data["frame"] = torch.tensor([[float(eps), float(fill), n, data["native"]]],
                                     device="cpu", dtype=torch.float32)
        data["points"] = pts.double()
        data["cells"] = tets.int()
        data["tets"] = nbr.int() + 1
        d = torch.cat(distances).float()
        shell = d < 0.95 * eps
        outside = (tets >= n).any(1) if data["native"] else (nbr < 0).any(1)
        free = ~(shell | outside)
        if (not torch.equal(solid[free], data["terminals"][:, 2].bool())
                or not solid[shell].all() or solid[outside & ~shell].any()):
            raise ValueError("Inconsistent replay partition")
        data["flags"] = torch.stack((shell.float(), outside.float(), solid.float(), d), 1)
        return result

    @contextlib.contextmanager
    def session():
        mod._solid_partition = observe
        try:
            yield
        finally:
            mod._solid_partition = original
        for name, key in (
            ("partition-frame", "frame"),
            ("shell-points", "shell"),
            ("shell-closest", "closest"),
            ("tet-sites", "points"),
            ("tet-cells-indices", "cells"),
            ("tet-neighbors-indices", "tets"),
            ("tet-flags", "flags"),
            ("cut-neighbors-indices", "neighbors"),
            ("cut-capacity", "capacity"),
            ("cut-terminals", "terminals"),
        ):
            value = data[key]
            if value.ndim != 2 or not 0 < value.numel() * value.element_size() <= 4_199_424 * 4:
                raise ValueError("Invalid partition frame")
            emit(name, value, str(value.dtype))

    return session()
