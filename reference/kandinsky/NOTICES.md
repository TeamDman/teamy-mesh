# Kandinsky3D notices

The reference for the native geometry stages is the ai-forever/Kandinsky3D repository, revision `9e93523d15308afc4dfe6a247b8640a82958b531`, licensed under [Apache 2.0](Apache-2.0.txt). The Rust, CUDA and LibTorch paths reimplement geometry, texture diffusion and six-view projection. The texture pipeline is informed by the upstream Python modules at the same revision. The Rust atlas and fill stages have their own implementation. Their launch contracts, tensor management, memory limits and instrumentation differ from the upstream Python extensions.

The static data in `marching-cases.hex` is adapted from the numeric Marching Cubes face cases in [libmesh/fmc.cu](https://github.com/ai-forever/Kandinsky3D/blob/9e93523d15308afc4dfe6a247b8640a82958b531/kandinsky3d/ops/libmesh/fmc.cu). Each line packs a case into one 64-bit value, least-significant nibble first. Edge IDs 0 through 11 specify triangle corners. Remaining nibbles are F. The table is validated before use.

NVIDIA CUTIL is excluded from upstream's grant. No CUTIL header is vendored here. The upstream implementation runs separately inside the rootless oracle. Model weights, gated encoders, renderers, images and other dependencies retain their own terms. This directory contains no checkpoint weights, generated assets or gated code.

## OpenCV inpainting

The native five-channel texture fill in `src/model/kandinsky/bake/` adapts the radius-three Navier–Stokes interpolation and arrival rules in [OpenCV 4.11.0 inpaint.cpp](https://github.com/opencv/opencv/blob/4.11.0/modules/photo/src/inpaint.cpp), blob `2f2f368fa13da0bc1426b71862205048c6ea0f94`. The Rust implementation combines all channels in one pass, uses a single time field and bounds each region. Reproduce this notice in materials accompanying a binary distribution.

```text
                       Intel License Agreement
               For Open Source Computer Vision Library

Copyright (C) 2000, Intel Corporation, all rights reserved.
Third party copyrights are property of their respective icvers.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

  * Redistribution's of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.

  * Redistribution's in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.

  * The name of Intel Corporation may not be used to endorse or promote products
    derived from this software without specific prior written permission.

This software is provided by the copyright holders and contributors "as is" and
any express or implied warranties, including, but not limited to, the implied
warranties of merchantability and fitness for a particular purpose are disclaimed.
In no event shall the Intel Corporation or contributors be liable for any direct,
indirect, incidental, special, exemplary, or consequential damages
(including, but not limited to, procurement of substitute goods or services;
loss of use, data, or profits; or business interruption) however caused
and on any theory of liability, whether in contract, strict liability,
or tort (including negligence or otherwise) arising in any way out of
the use of this software, even if advised of the possibility of such damage.
```
