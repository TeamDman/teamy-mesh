// SPDX-License-Identifier: MPL-2.0
// Packed FP16 geometry projections. The source may be a view into a
// wider concatenated QKV or MLP matrix. Only outputs are tightly packed.
#include <cuda_fp16.h>

namespace geometry {
__device__ __forceinline__ float butterfly(float value) {
    #pragma unroll
    for (int mask = 16; mask != 0; mask >>= 1) {
        value += __shfl_xor_sync(0xffffffffU, value, mask);
    }
    return value;
}

// A warp reduces a short head, eight warps reduce a residual vector.
__device__ __forceinline__ float combine(float value, bool whole, float* block) {
    value = butterfly(value);
    if (!whole) return value;
    const unsigned lane = threadIdx.x & 31;
    if (!lane) block[threadIdx.x / 32] = value;
    __syncthreads();
    float combined = butterfly(lane < 8 ? block[lane] : 0.f);
    __syncthreads();
    return combined;
}
}

// mode 0 = RMS, 1 = centered normalization, 2 = SwiGLU. Every group is
// one token, with one or more consecutive vectors of width channels.
// Modes 3 and 4 fuse the learned RMS scale or centered scale and bias.
extern "C" __global__ void mesh_geometry_rows(
    const __half* first, const __half* second, __half* destination,
    int groups, int heads, int width, int pitch, int mode) {
    if (blockDim.x != 256 || mode < 0 || mode > 4 || groups < 1 ||
        heads < 1 || width < 8 || width % 8 || pitch < heads * width) return;
    const int count = groups * heads;
    if (mode == 2) {
        const int token = blockIdx.x;
        if (token >= count || !second) return;
        const int in = (token / heads) * pitch + (token % heads) * width;
        for (int i = threadIdx.x; i < width; i += blockDim.x) {
            const float g = __half2float(first[in + i]);
            const float x = __half2float(second[in + i]);
            const float gated = (g / (1.f + expf(-g))) * x;
            destination[token * width + i] = __float2half_rn(gated);
        }
        return;
    }
    if (width > 2048) return;
    const bool whole = width > 256;
    const int row = whole ? blockIdx.x : blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= count) return;
    const int offset = (whole ? threadIdx.x : (threadIdx.x & 31)) * 8;
    __shared__ float reductions[8];
    float lane[8] = {};
    if (offset < width) {
        const int in = (row / heads) * pitch + (row % heads) * width + offset;
        #pragma unroll
        for (int j = 0; j < 8; ++j) lane[j] = __half2float(first[in + j]);
    }
    float mean = 0.f;
    if (mode == 1 || mode == 4) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) mean += lane[j];
        mean = geometry::combine(mean, whole, reductions) / width;
    }
    float square = 0.f;
    if (offset < width) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            lane[j] -= mean;
            square = __fmaf_rn(lane[j], lane[j], square);
        }
    }
    const float total = geometry::combine(square, whole, reductions);
    if (offset < width) {
        const float factor = rsqrtf(total / width + 1.e-6f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float value = lane[j] * factor;
            const int channel = offset + j;
            if (mode == 3) value *= __half2float(second[channel]);
            if (mode == 4) value = __fmaf_rn(value, __half2float(second[channel]),
                                             __half2float(second[width + channel]));
            destination[row * width + channel] = __float2half_rn(value);
        }
    }
}

// DiT uses a 2D or 3D split of each head. Positions have one FP64
// phase pair per token and axis, shared by 12 flow or 16 VAE heads.
extern "C" __global__ void mesh_geometry_rotate(
    const __half* input, const double* cosines, const double* sines,
    __half* result, int tokens, int axes, int pairs) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int heads = pairs == 8 ? 16 : 12;
    if (index >= tokens * heads * axes * pairs) return;
    const int row = index / pairs;
    const int k = index - row * pairs;
    const int offset = row * (2 * pairs) + k;
    const int phase = (row / (heads * axes) * axes + row % axes) * pairs + k;
    const double real = __half2float(input[offset]);
    const double imag = __half2float(input[offset + pairs]);
    const double sine = sines[phase], cosine = cosines[phase];
    const double x = __fma_rn(real, cosine, -__dmul_rn(imag, sine));
    const double y = __fma_rn(imag, cosine, __dmul_rn(real, sine));
    result[offset] = __float2half_rn(__double2float_rn(x));
    result[offset + pairs] = __float2half_rn(__double2float_rn(y));
}
