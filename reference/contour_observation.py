# SPDX-License-Identifier: MPL-2.0
# Injected only for the pinned synthetic Turbo Hybrid capture.
def contour_observer(emit):
    import contextlib
    import importlib
    import torch
    from comfy_extras import nodes_mesh_postprocess as ops
    from voyager import native

    module = importlib.import_module("comfy_extras.mesh3d.postprocess.remesh")
    original_dc = module._dual_contour
    original_split = module._split_touching_sheets
    stage = []

    def integer(name, value):
        if value.dtype not in (torch.int32, torch.long):
            raise ValueError("Expected synthetic remesh indices")
        host = value.detach().cpu()
        if not 0 < host.numel() <= 4_199_424 or host.min() < 0 or host.max() >= 129**3:
            raise ValueError("Unexpected remesh index range")
        emit(name, host.int(), "torch.int32")

    def positions(name, value):
        if value.ndim != 2 or value.shape[1] != 3 or value.dtype != torch.float32:
            raise ValueError("Expected unmodified float32 positions")
        emit(name, value.detach().cpu(), "torch.float32")

    def dual(voxels, distances, keys, resolution, scale, center, *args, **kwargs):
        result = original_dc(voxels, distances, keys, resolution, scale, center, *args, **kwargs)
        # Only the last pass carries the optional QEF and validity
        # parameters. Ignore the two auxiliary shell computations.
        if "tri_face_normals" not in kwargs:
            return result
        if (stage or resolution != 128 or kwargs["tri_face_normals"] is not None
                or kwargs.get("corner_valid") is not None or kwargs.get("qef_query") is not None
                or distances.dtype != torch.float32 or distances.shape != keys.shape):
            raise ValueError("Unexpected contour recipe")
        values = torch.tensor([float(scale), *center.detach().cpu().tolist()],
                              dtype=torch.float32, device="cpu")
        emit("contour-frame", values, "torch.float32")
        integer("contour-voxels", voxels)
        integer("contour-corners", keys)
        emit("contour-distance", distances.detach().cpu(), "torch.float32")
        positions("dual-points", result[0])
        integer("dual-indices", result[1])
        stage.append("dual")
        return result

    def split(vertices, triangles, *args, **kwargs):
        faces, sources = original_split(vertices, triangles, *args, **kwargs)
        if stage != ["dual"]:
            raise ValueError("Unexpected sheet split")
        positions("split-points", vertices.detach().cpu()[sources.detach().cpu().long()])
        integer("split-indices", faces)
        stage.append("split")
        return faces, sources

    def after(node, result):
        if node in (ops.RemeshMesh, ops.DecimateMesh):
            name = "remesh" if node is ops.RemeshMesh else "reduced"
            if (name == "remesh" and stage != ["dual", "split"]) or (
                    name == "reduced" and stage != ["dual", "split", "remesh"]):
                raise ValueError("Unexpected mesh processing order")
            v, f, _ = native.mesh_items(result[0])[0]
            positions(name + "-points", v)
            integer(name + "-indices", f)
            stage.append(name)

    @contextlib.contextmanager
    def observe():
        module._dual_contour, module._split_touching_sheets = dual, split
        try:
            yield after
            if stage != ["dual", "split", "remesh", "reduced"]:
                raise ValueError("Incomplete synthetic contour measurements")
        finally:
            module._dual_contour, module._split_touching_sheets = original_dc, original_split

    return observe()
