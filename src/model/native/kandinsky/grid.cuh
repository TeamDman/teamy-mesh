// SPDX-License-Identifier: MPL-2.0
// Sparse point set for bounded geometry decoding. One bit per possible
// voxel and one rank per word use 256 MiB even at 1024^3. An inclusive
// rank is also a one-based feature index, with no hash collisions.
namespace mesh_grid {
__device__ __forceinline__ int child(int parent, int offset, int side) {
    const int half_side = side >> 1;
    const int z = 2 * (parent % half_side) + (offset & 1);
    const int y = 2 * ((parent / half_side) % half_side) + ((offset >> 1) & 1);
    const int x = 2 * (parent / (half_side * half_side)) + (offset >> 2);
    return (x * side + y) * side + z;
}
__device__ __forceinline__ int neighbor(int code, int slot, int side) {
    const int x = code / (side * side) + slot / 9 - 1;
    const int y = (code / side) % side + (slot / 3) % 3 - 1;
    const int z = code % side + slot % 3 - 1;
    if (x < 0 || y < 0 || z < 0 || x >= side || y >= side || z >= side) return -1;
    return (x * side + y) * side + z;
}
__device__ __forceinline__ int locate(int code, const unsigned* mask, const int* rank) {
    if (code < 0) return 0;
    const unsigned bits = mask[code >> 5];
    const unsigned place = 1u << (code & 31);
    if ((bits & place) == 0u) return 0;
    return rank[code >> 5] - __popc(bits & ~(place | (place - 1u)));
}
}

// Inputs differ by operation. Rust checks their shapes and dtypes and the
// driver chooses the thread count. Every index remains checked on device.
extern "C" __global__ void mesh_geometry_grid(
    int op, int side, int count, int cells, int width,
    const int* keys, const unsigned char* occupied, unsigned* mask,
    const int* rank, const __half* values, void* output) {
    const int id = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int words = (side * side * side) / 32;
    if (op == 0) {
        if (id >= count * 8 || !occupied[id]) return;
        const int base = keys[id >> 3];
        if (base < 0 || base >= words * 4) return;
        const int center = mesh_grid::child(base, id & 7, side);
        #pragma unroll
        for (int r = 0; r < 27; ++r) {
            const int at = mesh_grid::neighbor(center, r, side);
            if (at >= 0) atomicOr(&mask[at >> 5], 1u << (at & 31));
        }
    } else if (op == 1) {
        if (id < words) static_cast<int*>(output)[id] = __popc(mask[id]);
    } else if (op == 2) {
        if (id >= words) return;
        unsigned bits = mask[id];
        int index = rank[id] - __popc(bits);
        while (bits != 0u && index >= 0 && index < cells) {
            static_cast<int*>(output)[index++] = id * 32 + __ffs(bits) - 1;
            bits &= bits - 1;
        }
    } else if (op == 3) {
        if (id >= cells * 27) return;
        const int key = keys[id / 27];
        if (key < 0 || key >= words * 32) return;
        const int neighbor = mesh_grid::neighbor(key, id % 27, side);
        const int row = mesh_grid::locate(neighbor, mask, rank);
        static_cast<int*>(output)[id] = (row >= 0 && row <= cells) ? row : 0;
    } else if (op == 4) {
        // One warp scatters a complete unique child from a parent tile.
        const int index = id / 32;
        if (index >= count * 8 || !occupied[index]) return;
        const int parent = keys[index / 8];
        if (parent < 0 || parent >= words * 4) return;
        const int code = mesh_grid::child(parent, index & 7, side);
        const int row = mesh_grid::locate(code, mask, rank) - 1;
        if (row < 0 || row >= cells) return;
        auto* result = static_cast<__half*>(output);
        for (int c = id % 32; c < width; c += 32) {
            result[row * width + c] = values[index * width + c];
        }
    }
}
