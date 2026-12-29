# SPDX-License-Identifier: MPL-2.0
# Synthetic BF16 hook exercise. The tiny mock network stays on the CPU.
import hashlib
import json
import os

wire = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)


seen = []

def event(phase, **fields):
    assert phase == "caddy trace"
    seen.append(fields["trace_part"]["name"])


def framing(net, sample):
    import io
    from types import SimpleNamespace
    import engine
    engine.configure(cpu=True)
    from voyager import native
    nodes = native.T2
    global wire
    output = wire
    real_call, real_sample = native.call, native.ksample
    fake_vae = SimpleNamespace(first_stage_model=SimpleNamespace(shape_dec=net, txt_dec=net))

    def synthetic(node, **kw):
        if node is nodes.Trellis2Conditioning:
            return [[[sample.float(), {"embeds":sample.float()}]]]
        if node in (nodes.Trellis2ShapeStage, nodes.Trellis2UpsampleStage):
            return None, None, {"coords":sample.new_zeros((1,4)).int()}
        return net(sample)

    try:
        wire = io.BytesIO()
        native.call = synthetic
        native.ksample = lambda: {"samples":sample}
        with caddy_capture(layers=True):
            native.call(nodes.Trellis2Conditioning)
            native.ksample()
            native.call(nodes.Trellis2ShapeStage)
            native.ksample()
            native.call(nodes.Trellis2UpsampleStage)
            native.ksample()
            # The real engine decodes shape before sampling texture.
            native.call(nodes.VaeDecodeShapeTrellis, vae=fake_vae)
            native.ksample()
            native.call(nodes.VaeDecodeTextureTrellis, vae=fake_vae)
        if native.call is not synthetic or seen != ["conditioning-512","conditioning-1024","structure",
                "occupancy-32","shape512","occupancy-64","shape1024","texture","surface-layers","texture-layers"]:
            raise ValueError("Unexpected frame sequence")
    finally:
        native.call, native.ksample = real_call, real_sample
        wire = output


def run():
    if os.getuid() != 10001 or os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Expected an unprivileged CPU-only container")
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)

    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.norm = nn.Identity(), nn.Identity()
            self.mlp = nn.Sequential(nn.Identity(), nn.Identity(), nn.Identity())

        def forward(self, x):
            return self.mlp(self.norm(self.conv(x)))

    class Up(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv2 = nn.Identity()

        def forward(self, x):
            return self.conv2(x), None

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.from_latent, self.output_layer = nn.Identity(), nn.Identity()
            self.blocks = nn.ModuleList(nn.ModuleList([Residual() for _ in range(n)] + [Up()])
                                        for n in [4, 16, 8, 4])

        def forward(self, x):
            x = self.from_latent(x)
            for stage in self.blocks:
                for layer in stage:
                    x = layer(x)
                x, _ = x
            return self.output_layer(x)

    net = Tiny()
    sample = torch.arange(64).view(8,8).to(torch.bfloat16)
    packets = []
    expected = list(hashlib.sha256(sample.view(torch.uint8).numpy()).digest())
    codes = [0, 1]
    for count in [4, 16, 8, 4]:
        codes += list(range(2, 8)) * count + [8, 9]
    codes += [10, 11]
    for target in (False, True):
        with decoder_layers(net, target, lambda *packet: packets.append(packet)):
            if not torch.equal(net(sample), sample):
                raise ValueError("Altered graph")
        name, data, dtype = packets[-1]
        if name != ("texture-layers" if target else "surface-layers") or dtype != "torch.float32":
            raise ValueError("Wrong output measurement")
        if data.tolist() != [[i, code, 8, 8, *expected] for i, code in enumerate(codes)]:
            raise ValueError("Altered layer digest or order")
    try:
        with decoder_layers(net, False, None):
            raise InterruptedError("forced cancellation")
    except InterruptedError:
        pass
    framing(net, sample)
    if any(m._forward_hooks or m._forward_pre_hooks for m in net.modules()):
        raise ValueError("Observer leaked")
    wire.write(json.dumps(dict(rows=len(codes), frames=len(packets), ordered=len(seen), restored=True, cpu=True,
                               version=torch.__version__)).encode("utf-8"))
    wire.flush()


run()
