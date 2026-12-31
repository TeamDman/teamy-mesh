# SPDX-License-Identifier: MPL-2.0
"""Checkpoint-backed conditioning from the pinned upstream geometry path."""
from common import check, save
from contextlib import nullcontext
import os
from PIL import Image
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoImageProcessor
import torch
from kandinsky3d.dino_encoder import load_geometry_image_encoder
from kandinsky3d.image_processor import Kandinsky3DImageProcessor, encode_dino_condition


@torch.no_grad()
def main():
    policy = os.environ.get("MESH_ENCODER_ATTENTION", "auto")
    assert policy in ("auto", "efficient")
    check("before_encoder", policy=policy)
    encoder = load_geometry_image_encoder("/weights/encoder", device="cuda", revision=None, local_files_only=True)
    processor = AutoImageProcessor.from_pretrained("/weights/encoder", local_files_only=True)
    canvas = Kandinsky3DImageProcessor().preprocess(Image.open("/input.png"), device="cuda")
    check("encoder_loaded", attention=encoder.config._attn_implementation, processor=type(processor).__name__)
    for stage, size, masked in (("detail", 1024, True), ("coarse", 768, False)):
        check("before_" + stage)
        captured = {}

        def observe(_, args, kwargs):
            captured["pixels"] = kwargs["pixel_values"].detach()

        def tap(name):
            def capture(_, args, result):
                captured[name] = result.detach()
            return capture

        hooks = [encoder.register_forward_pre_hook(observe, with_kwargs=True)]
        for name, module in (("embed", encoder.embeddings), ("block0", encoder.layer[0]), ("last", encoder.layer[-1])):
            hooks.append(module.register_forward_hook(tap(name)))
        original = torch.nn.functional.scaled_dot_product_attention

        def attention(query, key, value, *args, **kwargs):
            result = original(query, key, value, *args, **kwargs)
            if "attention" not in captured:
                # The registered operator runs after autocast. RoPE makes
                # only Q/K float32 at the Python call boundary.
                assert torch.is_autocast_enabled("cuda")
                dtype = torch.get_autocast_dtype("cuda")
                assert dtype == torch.bfloat16 and result.dtype == dtype
                q, k, v = (x.to(dtype) for x in (query, key, value))
                which = torch._fused_sdp_choice(q, k, v, *args, **kwargs)
                check(stage + "_block0_attention", backend=int(which), policy=policy, dtype=str(dtype))
                for name, t in (("q", q), ("k", k), ("v", v), ("attention", result)):
                    captured[name] = t.detach().float().cpu()
            return result

        try:
            torch.nn.functional.scaled_dot_product_attention = attention
            context = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if policy == "efficient" else nullcontext()
            with context:
                cond = encode_dino_condition(canvas if masked else canvas.clone(), encoder, processor,
                                             img_res=size, mask_image=masked, luma=True, dino_dtype=torch.float32)
        finally:
            torch.nn.functional.scaled_dot_product_attention = original
            for hook in hooks:
                hook.remove()
        captured.update(features=cond.features[0], positions=cond.positions[0], cls=cond.token)
        for name, value in captured.items():
            save(stage + "_" + name, value)
        check(stage, features=list(cond.features[0].shape))
        del captured, cond


main()
check("complete", policy=os.environ.get("MESH_ENCODER_ATTENTION", "auto"))
