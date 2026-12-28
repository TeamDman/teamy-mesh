// Only this translation unit crosses the LibTorch C++ accelerator ABI. Keep
// the numerical graph, admission policy and result validation in Rust.
#include <ATen/DeviceAccelerator.h>
#include <cstdint>

#ifdef MESH_CUDA_SDK
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/native/transformers/cuda/sdp_utils.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif

extern "C" int mesh_accelerator(int operation, std::int64_t* stats, std::uint32_t ceiling_mib) noexcept {
    try {
        using namespace at::accelerator;
        const auto kind = getAccelerator();
        if (!kind || *kind != c10::DeviceType::CUDA || deviceCount() != 1) {
            return 2;
        }
        constexpr c10::DeviceIndex gpu = 0;
        switch (operation) {
            case 0: // Synchronize one block so cancellation cannot queue an entire job.
                synchronizeDevice(gpu);
                return 0;
            case 1:
                resetPeakStats(gpu);
                break;
            case 2:
                break;
            case 3:
                synchronizeDevice(gpu);
#ifdef MESH_CUDA_SDK
                // The handle pool keeps this process's GEMM scratch alive
                // after tensor owners drop. Return it before counting bytes.
                at::cuda::clearCublasWorkspaces();
#endif
                emptyCache();
                break;
            case 4: {
#ifdef MESH_CUDA_SDK
                namespace allocator = c10::cuda::CUDACachingAllocator;
                // The environment is a first line of defense. Enforce the
                // ceiling on this process's live allocator and read it back.
                // Never raise a stricter pre-existing limit.
                const auto* props = at::cuda::getDeviceProperties(gpu);
                constexpr std::uint64_t mib = 1u << 20;
                if (!props || props->totalGlobalMem < 24500 * mib ||
                        props->totalGlobalMem > 24576 * mib ||
                        ceiling_mib == 0 || ceiling_mib > 12282) return 7;
                const auto bytes = static_cast<std::uint64_t>(ceiling_mib) * mib;
                const auto ceiling = static_cast<double>(bytes) /
                    static_cast<double>(props->totalGlobalMem);
                if (!(ceiling > 0.0 && ceiling <= 0.5)) return 7;
                const auto previous = allocator::getMemoryFraction(gpu);
                if (!(previous > 0.0 && previous <= 1.0)) return 4;
                if (previous > ceiling) allocator::setMemoryFraction(ceiling, gpu);
                const auto limit = allocator::getMemoryFraction(gpu);
                return limit > 0.0 && limit <= ceiling ? 0 : 5;
#else
                return 6;
#endif
            }
            case 5: // Read-only capability observation inside a guarded diagnostic.
#ifdef MESH_CUDA_SDK
                stats[0] = sdp::is_flash_attention_available() ? 1 : 0;
                stats[1] = at::globalContext().userEnabledFlashSDP() ? 1 : 0;
                return 0;
#else
                return 6;
#endif
            default:
                return 3;
        }
        const auto s = getDeviceStats(gpu);
        constexpr auto total = static_cast<std::size_t>(
            c10::CachingAllocator::StatType::AGGREGATE);
        stats[0] = s.reserved_bytes[total].current;
        stats[1] = s.reserved_bytes[total].peak;
        stats[2] = s.allocated_bytes[total].current;
        stats[3] = s.allocated_bytes[total].peak;
        return 0;
    } catch (...) {
        // Never unwind through the C boundary.
        return 1;
    }
}
