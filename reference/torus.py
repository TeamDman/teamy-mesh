# SPDX-License-Identifier: MPL-2.0
"""Deterministic integer-grid torus shared by the model-free CPU probes."""


def irregular_torus():
    arc = [(64, 0), (59, 24), (45, 45), (24, 59)]
    circle = []
    for _ in range(4):
        circle.extend(arc)
        arc = [(-y, x) for x, y in arc]
    points, faces = [], []
    for i, (u, v) in enumerate(circle):
        for j, (r, z) in enumerate(circle):
            value = (i * 103 + j * 57 + i * j * 13 + j * j * 43) % 97
            points.append([((176 + r)*u + value-48)/32768, ((176 + r)*v + (value*7)%91-45)/32768,
                           (z*64 + (value*23)%101-50)/32768])
            a, b = i*16+j, (i+1)%16*16+j
            c, d = i*16+(j+1)%16, (i+1)%16*16+(j+1)%16
            faces.extend([[a, b, c], [c, b, d]])
    return points, faces
