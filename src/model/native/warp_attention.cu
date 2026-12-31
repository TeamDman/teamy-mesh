// Experimental sm_89 attention for the native flow passes.
// One warp owns sixteen queries from one 128-channel head. Q, K and the
// output contain pairs of contiguous bfloat16 values. V is transposed and
// zero padded up to a multiple of 32 keys by the checked Rust caller.
#include "kandinsky/rows.cuh"
#include "kandinsky/grid.cuh"
#include "kandinsky/field.cuh"
#include "kandinsky/marching.cuh"
#include "kandinsky/anchors.cuh"
#include "kandinsky/convolution.cuh"
#include "kandinsky/reduction.cuh"
#include "kandinsky/orientation.cuh"

using Word = unsigned int;

__device__ __forceinline__ float exp_two(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ Word pair_bf16(float low, float high) {
    Word word;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(word) : "f"(high), "f"(low));
    return word;
}

// A uses four register pairs, B two register pairs. The existing C
// fragment is also the destination. Keep the full float accumulator across
// successive 16-wide products and across rescaled value tiles.
__device__ __forceinline__ void product(float (&c)[4], const Word (&a)[4], Word b0, Word b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
}

__device__ __forceinline__ float quad_sum(float x, int mode) {
    const int first = (mode & 8) ? 1 : 2;
    x += __shfl_xor_sync(0xffffffffu, x, first);
    return x + __shfl_xor_sync(0xffffffffu, x, 3 - first);
}

// A pair names exactly the two 32-bit fragments used by one tensor
// core B operand. The packed launch gives consecutive pairs to adjacent
// lanes. Score arithmetic, key order and all tile bounds stay identical.
struct __align__(8) Pair { Word low, high; };
static_assert(sizeof(Pair) == 8, "Two bfloat16 pairs per lane");

template<bool Paired>
__device__ __forceinline__ void attend(
    const Word* __restrict__ query, const Word* __restrict__ key,
    const Word* __restrict__ value_t, const Word* __restrict__ key_tail,
    const Word* __restrict__ value_tail, Word* __restrict__ output,
    int queries, int keys, int mode) {
    // Enforced host launch geometry. No data-dependent input dimensions.
    if (blockDim.x != 32 || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != queries / 16 || gridDim.y > 24 || gridDim.z > 8 ||
        queries <= 0 || queries > 4096 || queries % 16 != 0 ||
        keys <= 0) return;
    if (gridDim.z > 1 && (!Paired || queries != 1024)) return;
    // At most 13,469 keys in the streamed path. No key segment
    // contains more than 8,192 rows. Process three heads per launch.
    if (keys > 4096 && (gridDim.y > 3 || queries > 1024 || keys > 13469 || mode != 21)) return;
    if (keys > 8192 && (!key_tail || !value_tail)) return;
    if constexpr (Paired) {
        if (gridDim.y != 3 || queries > 1024 || mode != 21) return;
    }

    constexpr float scale = 0.127517431974411f; // log2(e) / sqrt(128)
    const int lane = threadIdx.x;
    const int group = lane >> 2;
    const int col = lane & 3;
    const int head = blockIdx.y;
    const int row = blockIdx.x * 16 + group;
    const int blocks = (keys + 31) / 32;
    // Input is contiguous in each head. Output is contiguous in each
    // guarded page, with 256 BF16 channels before and after its payload.
    const int page = blockIdx.z;
    const int row_start = ((head * gridDim.z + page) * queries + row) * 64 + col;
    const int out_start = page * (gridDim.y * queries * 64 + 256) + (head * queries + row) * 64 + col;
    const float minus_inf = __uint_as_float(0xff800000u);

    Word a[8][4];
    #pragma unroll
    for (int part = 0; part < 8; ++part) {
        const int base = row_start + part * 8;
        a[part][0] = query[base];
        a[part][1] = query[base + 8*64];
        a[part][2] = query[base + 4];
        a[part][3] = query[base + 8*64 + 4];
    }
    float peaks[2] = {minus_inf, minus_inf};
    float mass[2] = {};
    float result[16][4] = {};
    #pragma unroll 1
    for (int tile = blocks - 1; tile >= 0; --tile) {
        float p[4][4] = {};
        const int begin = tile * 32;
        const bool tail = begin >= 8192;
        const int start = tail ? 8192 : 0;
        const int span = tail ? keys - start : (keys > 8192 ? 8192 : keys);
        const Word* here_k = tail ? key_tail : key;
        const Word* here_v = tail ? value_tail : value_t;
        const int tiles = (span + 31) / 32;
        const int v_pitch = tiles * 16; // in pairs
        const int segment = head * tiles + (begin - start) / 32;
        #pragma unroll
        for (int part = 0; part < 8; ++part) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                if constexpr (Paired) {
                    // Host padding fills out the last tile with zeros. The
                    // usual score mask still removes its softmax mass.
                    const int at = ((segment * 8 + part) * 4 + n) * 32 + lane;
                    const Pair key_words = reinterpret_cast<const Pair*>(here_k)[at];
                    product(p[n], a[part], key_words.low, key_words.high);
                } else {
                    const int source = begin + n*8 + group;
                    const int at = (head * span + source - start) * 64 + part*8 + col;
                    const Word b0 = source < keys ? here_k[at] : 0;
                    const Word b1 = source < keys ? here_k[at + 4] : 0;
                    product(p[n], a[part], b0, b1);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float top = peaks[r];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float &x = p[n][2*r+j];
                    if (begin + n*8 + col*2 + j >= keys) x = minus_inf;
                    top = fmaxf(top, x);
                }
            }
            top = quad_max(top);
            const float alpha = exp_two((peaks[r] - top) * scale);
            const float offset = __fmul_rn(top, scale);
            peaks[r] = top;
            // Isolate the effect of fusing the rescale and first term.
            const float previous = mass[r];
            const bool tile_first = mode & 32;
            const bool fused = mode & 16;
            float local = 0.0f;
            const float rounded = __fmul_rn(previous, alpha);
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                result[n][2*r] *= alpha;
                result[n][2*r+1] *= alpha;
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float &x = p[n][2*r+j];
                    const float shifted = (mode & 1) ? __fmul_rn(x, scale) - offset : __fmaf_rn(x, scale, -offset);
                    x = exp_two(shifted);
                    if (!(mode & 2)) {
                        if (!tile_first && !n && !j) {
                            local = fused ? __fmaf_rn(previous, alpha, x) : rounded + x;
                        } else {
                            local += x;
                        }
                    }
                }
                if (mode & 2) {
                    const float pair = p[n][2*r] + p[n][2*r+1];
                    if (!tile_first && !n) {
                        local = fused ? __fmaf_rn(previous, alpha, pair) : rounded + pair;
                    } else {
                        local += pair;
                    }
                }
            }
            mass[r] = !tile_first ? local :
                (fused ? __fmaf_rn(previous, alpha, local) : rounded + local);
        }
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            Word weights[4];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = 2*part+j;
                weights[2*j] = pair_bf16(p[n][0], p[n][1]);
                weights[2*j+1] = pair_bf16(p[n][2], p[n][3]);
            }
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                if constexpr (Paired) {
                    const int at = ((segment * 2 + part) * 16 + n) * 32 + lane;
                    const Pair values = reinterpret_cast<const Pair*>(here_v)[at];
                    product(result[n], weights, values.low, values.high);
                } else {
                    const int channel = n*8 + group;
                    const int at = (head * 128 + channel) * v_pitch + (begin-start)/2 + part*8 + col;
                    product(result[n], weights, here_v[at], here_v[at+4]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float total = quad_sum(mass[r], mode);
        const float inv = (mode & 4) ? __frcp_rn(total) : __fdividef(1.0f, total);
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            output[out_start + r*8*64 + n*4] = pair_bf16(
                result[n][2*r] * inv, result[n][2*r+1] * inv);
        }
    }
}

extern "C" __global__ void mesh_attention(
    const Word* __restrict__ query, const Word* __restrict__ key,
    const Word* __restrict__ value_t, const Word* __restrict__ key_tail,
    const Word* __restrict__ value_tail, Word* __restrict__ output,
    int queries, int keys, int mode) {
    attend<false>(query, key, value_t, key_tail, value_tail, output, queries, keys, mode);
}

extern "C" __global__ void mesh_attention_paired(
    const Word* __restrict__ query, const Word* __restrict__ key,
    const Word* __restrict__ value_t, const Word* __restrict__ key_tail,
    const Word* __restrict__ value_tail, Word* __restrict__ output,
    int queries, int keys, int mode) {
    if (mode != 21) return;
    attend<true>(query, key, value_t, key_tail, value_tail, output, queries, keys, 21);
}
