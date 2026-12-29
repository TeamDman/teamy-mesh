# SPDX-License-Identifier: MPL-2.0
# Included only in an export-only command. No model or weights are mounted.
def validate_trace(data, args):
    import hashlib
    if (len(data) != 222953088 or hashlib.sha256(data).hexdigest() !=
            "33afe78d8d28da2fd0e1fd65e619c689551e3c99d764d3b89149728df13a383c"):
        raise ValueError("Use the unmodified synthetic decoder recording")
    if vars(args) != dict(variant="turbo", exporter="hybrid", seed=42, triangles=20000,
                          texture=1024, remesh=128, resolution=1024):
        raise ValueError("Only the archived Hybrid export preset is qualified")


def replay_emit(name, data, original_dtype):
    import hashlib
    import torch
    if data.device.type != "cpu" or data.numel() > 4_199_424:
        raise ValueError("Unexpected replay observation size")
    raw = data.contiguous().numpy().tobytes()
    part = dict(name=name, shape=list(data.shape), dtype=original_dtype,
                size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                torch_version=str(torch.__version__))
    event("caddy trace", length=len(raw), trace_part=part)
    wire.write(raw)
    wire.flush()


def replay_contour(data, output, args, timings):
    from voyager import native
    import torch
    import engine
    import numpy as np
    # Read the exact contiguous synthetic tensors via the private stdio pipe.
    # Only the local reference uses Y-up cells. Undo the archive's XYZ packing.
    stream = memoryview(data)
    count, faces = 3481569, 6974194
    offset = 0

    def tensor(rows, columns, dtype):
        nonlocal offset
        size = rows * columns * 4
        array = np.frombuffer(stream[offset:offset + size], dtype).reshape(rows, columns)
        offset += size
        return torch.from_numpy(array.copy())

    packed = tensor(count, 1, "<i4").view(-1)
    xyz = torch.stack((packed >> 20, packed & 1023, 1023 - ((packed >> 10) & 1023)), dim=1)
    vertices = tensor(count, 3, "<f4")
    indices = tensor(faces, 3, "<i4")
    widened = tensor(count, 6, "<f4")
    colors = widened.to(torch.bfloat16)
    if offset != len(stream) or not torch.equal(colors.float(), widened):
        raise ValueError("Expected an exact bfloat16 color round trip")
    del widened, packed
    mesh = (vertices, indices, xyz, colors, 1024)
    original = native.call

    def observed(node, *a, **kw):
        result = original(node, *a, **kw)
        after(node, result)
        return result

    import contextlib
    graph = solid_observer(replay_emit) if "solid_observer" in globals() else contextlib.nullcontext()
    with graph, contour_observer(replay_emit) as after:
        native.call = observed
        try:
            with engine.stage(timings, "export"):
                parts = engine.export(mesh, output, args.exporter, args.triangles,
                                      args.texture, args.remesh)
        finally:
            native.call = original
    return {"export_s": parts, "raw_triangles": faces, "voxel_resolution": 1024}
