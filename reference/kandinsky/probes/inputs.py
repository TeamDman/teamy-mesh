# SPDX-License-Identifier: MPL-2.0
"""Capture CPU input boundaries in the offline Podman reference only.

This script exercises the pinned project's real canvas, BCC grid, masking,
position calculation, scheduler and Euler steps. No network or checkpoint is
needed. The encoder tap deliberately stops at luminance and patch positions.
Its sentinel output is discarded and never used for neural comparisons.
"""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from kandinsky3d.image_processor import (
    Kandinsky3DImageProcessor, encode_dino_condition, prepare_canvas,
)
from kandinsky3d.runtime.mesh_utils import get_bcc
from kandinsky3d.schedulers import KandinskyFlowMatchEulerScheduler


def digest(array):
    if isinstance(array, torch.Tensor):
        array = array.contiguous().cpu().numpy()
    return sha256(array.tobytes(order="C")).hexdigest()


def fixture(width, height, left, top):
    y, x = np.indices((height, width))
    region = (x >= left) & (x < width - 3) & (y >= top) & (y < height - 2)
    return np.stack([
        (x * 23 + y * 17) % 256, x % 256, (y * 3) % 256,
        region * (1 + (x + 7 * y) % 255),
    ], axis=-1).astype(np.uint8)


def condition(tensor, size, mask):
    captured = {}

    def record(*, images, **kwargs):
        captured["luma_sha256"] = digest(images[0, 0])
        return {"pixel_values": images}

    def stop(**kwargs):
        # Retain only a token axis for the project's original mask and positions.
        hidden = torch.zeros((1, 5 + (size // 16) ** 2, 1))
        return SimpleNamespace(hidden_states=[hidden], last_hidden_state=hidden)

    item = encode_dino_condition(
        tensor, stop, record, img_res=size, mask_image=mask, luma=True,
        dino_dtype=torch.float32,
    )
    positions = item.positions[0]
    return dict(captured, size=size, tokens=len(positions), positions_sha256=digest(positions))


def prepare(rgba):
    canvas = prepare_canvas(rgba, 1024, recenter=True, obj_scale=0.975)
    tensor = Kandinsky3DImageProcessor().preprocess(Image.fromarray(rgba))
    return dict(
        canvas_sha256=digest(canvas), half_sha256=digest(tensor),
        coarse=condition(tensor, 768, False), detail=condition(tensor, 1024, True),
    )


def flow(count):
    scheduler = KandinskyFlowMatchEulerScheduler(shift=3)
    scheduler.set_timesteps(count, device="cpu")
    state = torch.tensor([1., -0.75, 4., 0.125], dtype=torch.float32)
    positive = torch.tensor([0.125, -0.5, 2.5, 1.25], dtype=torch.float16)
    negative = torch.tensor([-0.5, 2., 1., 0.], dtype=torch.float16)
    states = []
    guided = 0
    for i, step in enumerate(scheduler.timesteps):
        pred = positive
        if 0.5 <= float(scheduler.sigmas[i]) <= 1.:
            pred = pred.float() + 3 * (pred.float() - negative.float())
            guided += 1
        state = scheduler.step(pred, step, state).prev_sample
        states.append(state)
    return dict(steps=count, guided=guided, sigma_sha256=digest(scheduler.sigmas),
                states_sha256=digest(torch.stack(states)))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    grid = get_bcc("cpu", m=16)
    result = dict(
        bcc_points=len(grid), bcc_sha256=digest(grid),
        coarse_flow=flow(50), detail_flow=flow(30),
        images={name: prepare(data) for name, data in [
            ("interior", fixture(37, 23, 5, 4)),
            ("edge", fixture(95, 64, 0, 4)),
            ("shrink", fixture(1024, 1024, 2, 4)),
            ("large", fixture(1317, 869, 107, 20)),
        ]},
    )
    if Path("/input.png").exists():
        result["images"]["caddy"] = prepare(np.asarray(Image.open("/input.png")))
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
