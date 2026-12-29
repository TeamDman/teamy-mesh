# SPDX-License-Identifier: MPL-2.0
# Included in the pinned rootless worker command. Diagnostic transfer is
# available only for one fixed synthetic PNG and the original Turbo preset.
def validate_trace(data, args):
    import hashlib
    expected = "5e4878890c8f9b8e0feb8d300a5e551957a9fae3ed68ad26a84aa0c283cb7fb9"
    if hashlib.sha256(data).hexdigest() != expected or vars(args) != dict(
        variant="turbo", exporter="hybrid", seed=42, triangles=20000,
        texture=1024, remesh=128, resolution=1024
    ):
        raise ValueError("Trace requires the original synthetic tea caddy preset")


def caddy_capture(operators=False, sparse_operators=False, step_inputs=False, decoders=False, layers=False, contour=False):
    import contextlib
    import hashlib
    import torch
    from voyager import native as native

    original_call = native.call
    original_sample = native.ksample
    if int(operators) + int(sparse_operators) + int(decoders) + int(layers) + int(contour) > 1:
        raise ValueError("Select one diagnostic")
    surface = []
    pending = []
    steps = []
    stages = iter(("structure", "shape512", "shape1024", "texture"))

    def emit(name, data, original_dtype):
        if data.device.type != "cpu" or data.numel() > 4_199_424:
            raise ValueError("Unexpected reference packet size")
        raw = data.contiguous().numpy().tobytes()
        part = dict(name=name, shape=list(data.shape), dtype=original_dtype,
                    size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                    torch_version=str(torch.__version__))
        event("caddy trace", length=len(raw), trace_part=part)
        wire.write(raw)
        wire.flush()

    def floating(name, tensor):
        if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Unexpected reference dtype")
        # Move the original value first. Widening on CPU preserves the
        # representable values and requires no second GPU allocation.
        emit(name, tensor.detach().cpu().float(), str(tensor.dtype))

    def grid(side, coords):
        if coords.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer grid coordinates")
        xyz = coords.detach().cpu().long()
        if xyz.ndim != 2 or xyz.shape[1] != 4 or not 0 < xyz.shape[0] <= 32768:
            raise ValueError("Unexpected sparse coordinate count")
        if torch.any(xyz[:, 0] != 0) or torch.any(xyz[:, 1:] < 0) or torch.any(xyz[:, 1:] >= side):
            raise ValueError("Out of range grid coordinates")
        ids = (xyz[:, 1] * side + xyz[:, 2]) * side + xyz[:, 3]
        if torch.any(ids[1:] <= ids[:-1]):
            raise ValueError("Sparse coordinates must be in increasing mask order")
        mask = torch.zeros(side**3, dtype=torch.uint8, device="cpu")
        mask[ids] = 1
        emit("occupancy-" + str(side), mask.view(side, side, side), str(coords.dtype))

    def call(node, *args, **kwargs):
        hook = contextlib.nullcontext()
        if layers and node in (native.T2.VaeDecodeShapeTrellis, native.T2.VaeDecodeTextureTrellis):
            texture = node is native.T2.VaeDecodeTextureTrellis
            vae = kwargs["vae"].first_stage_model
            hook = decoder_layers(vae.txt_dec if texture else vae.shape_dec,
                                  texture, lambda *row: pending.append(row))
        with hook:
            result = original_call(node, *args, **kwargs)
        if contour:
            observe_node(node, result)
        if decoders and node is native.T2.VaeDecodeShapeTrellis:
            if surface or kwargs["samples"].get("model_frame") != "z_up":
                raise ValueError("Unexpected synthetic shape frame")
            vertices, faces, _ = native.mesh_items(result[0])[0]
            surface.append(capture_surface(vertices, faces, result[1]))
        if decoders and node is native.T2.VaeDecodeTextureTrellis:
            if len(surface) != 1 or kwargs["samples"].get("model_frame") != "z_up":
                raise ValueError("Unexpected synthetic material frame")
            emit_decoders(surface.pop(), result[0], emit)
        if node is native.T2.Trellis2Conditioning:
            positive = result[0][0]
            floating("conditioning-512", positive[0])
            floating("conditioning-1024", positive[1]["embeds"])
        if node is native.T2.Trellis2ShapeStage:
            grid(32, result[2]["coords"])
        if node is native.T2.Trellis2UpsampleStage:
            grid(64, result[2]["coords"])
        return result

    def sample(*args, **kwargs):
        name = next(stages)
        enabled = sparse_operators and name in ("shape1024", "texture")
        if enabled:
            with euler_packets(step_inputs, name, lambda *part: steps.append(part)) as velocities:
                with structure_operators(True, lambda *packet: pending.append(packet), name, velocities):
                    result = original_sample(*args, **kwargs)
        else:
            result = original_sample(*args, **kwargs)
        floating(name, result["samples"])
        return result

    observe_node = None

    @contextlib.contextmanager
    def capture():
        nonlocal observe_node
        native.call, native.ksample = call, sample
        try:
            hook = contour_observer(emit) if contour else contextlib.nullcontext()
            with (structure_operators(True, emit) if operators else contextlib.nullcontext()), hook as observe_node:
                yield
                if next(stages, None) is not None:
                    raise ValueError("Incomplete caddy prediction")
                if layers:
                    if [row[0] for row in pending] != ["surface-layers", "texture-layers"]:
                        raise ValueError("Missing decoder layer observations")
                    for row in pending:
                        emit(*row)
                if sparse_operators:
                    if [packet[0] for packet in pending] != ["shape1024-operators", "texture-operators"]:
                        raise ValueError("Missing sparse stage observations")
                    if len(steps) != (8 if step_inputs else 0):
                        raise ValueError("Missing Euler measurements")
                    for packet in pending + steps:
                        emit(*packet)
        finally:
            native.call, native.ksample = original_call, original_sample

    return capture()
