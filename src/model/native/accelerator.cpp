// Only this translation unit crosses the LibTorch C++ accelerator ABI. Keep
// the numerical graph, admission policy and result validation in Rust.
#include <ATen/DeviceAccelerator.h>
#include <cstdint>

#ifdef MESH_CUDA_SDK
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/native/transformers/cuda/sdp_utils.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif


#ifdef MESH_CUDA_SDK
namespace {
// A stage owns only its own clamp. Do not exceed the inherited fraction or
// undo a change made by another allocator user. A changed value is an error.
struct SessionCap {
    double inherited = 0;
    double last = 0;
    constexpr double next(double previous, double requested) const noexcept {
        if (last != 0 && previous != last) return 0;
        const double original = last == 0 ? previous : inherited;
        return requested < original ? requested : original;
    }
};
static_assert(SessionCap{}.next(0.5, 0.1) == 0.1);
static_assert(SessionCap{0.5, 0.1}.next(0.1, 0.2) == 0.2);
static_assert(SessionCap{0.15, 0.1}.next(0.1, 0.2) == 0.15);
static_assert(SessionCap{0.5, 0.1}.next(0.08, 0.2) == 0);
}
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
            case 4:
            case 6:
            case 7: {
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
                if (operation == 6 || operation == 7) {
                    // A session transition is authorized only on a completely
                    // empty allocator and for a measured per-stage ceiling.
                    if (operation == 7) {
                        // Native Kandinsky, encoder or geometry. Never increase
                        // an inherited clamp even after the encoder has retired.
                        if (ceiling_mib != 6144 && ceiling_mib != 12240) return 8;
                    } else if (ceiling_mib != 1024 && ceiling_mib != 2304 &&
                               ceiling_mib != 4096 && ceiling_mib != 4352 && ceiling_mib != 5120) return 8;
                    const auto snapshot = getDeviceStats(gpu);
                    constexpr auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
                    if (snapshot.allocated_bytes[all].current || snapshot.reserved_bytes[all].current) return 9;
                    static thread_local SessionCap session;
                    const double target = session.next(previous, ceiling);
                    if (!(target > 0 && target <= ceiling)) return 10;
                    if (previous != target) allocator::setMemoryFraction(target, gpu);
                    const double actual = allocator::getMemoryFraction(gpu);
                    if (!(actual > 0 && actual <= target)) return 5;
                    if (session.last == 0) session.inherited = previous;
                    session.last = actual;
                    return 0;
                }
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
