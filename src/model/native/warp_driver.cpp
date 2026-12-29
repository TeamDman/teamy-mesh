// The driver module exists only inside an admitted Mesh CUDA stage. Open the
// system driver on demand, load only the linked-in sm_89 image, and complete
// every launch before returning the borrowed tensor addresses to Rust.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <memory>

namespace {
struct Kernel {
    Kernel() = default;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    HMODULE driver = nullptr;
    CUmodule module = nullptr;
    CUfunction entry = nullptr;
    CUfunction paired = nullptr;
    decltype(&cuModuleLoadData) load = nullptr;
    decltype(&cuModuleGetFunction) lookup = nullptr;
    decltype(&cuLaunchKernel) launch = nullptr;
    decltype(&cuStreamSynchronize) wait = nullptr;
    decltype(&cuModuleUnload) unload = nullptr;

    int open(const void* image) noexcept {
        driver = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!driver) return -2;
        load = reinterpret_cast<decltype(load)>(GetProcAddress(driver, "cuModuleLoadData"));
        lookup = reinterpret_cast<decltype(lookup)>(GetProcAddress(driver, "cuModuleGetFunction"));
        launch = reinterpret_cast<decltype(launch)>(GetProcAddress(driver, "cuLaunchKernel"));
        wait = reinterpret_cast<decltype(wait)>(GetProcAddress(driver, "cuStreamSynchronize"));
        unload = reinterpret_cast<decltype(unload)>(GetProcAddress(driver, "cuModuleUnload"));
        if (!load || !lookup || !launch || !wait || !unload) return -3;
        const auto status = load(&module, image);
        if (status != CUDA_SUCCESS) return status;
        const auto initial = lookup(&entry, module, "mesh_attention");
        if (initial != CUDA_SUCCESS) return initial;
        return lookup(&paired, module, "mesh_attention_paired");
    }

    int close() noexcept {
        const int status = module && unload ? unload(module) : 0;
        module = nullptr;
        if (driver) {
            const auto released = FreeLibrary(driver);
            driver = nullptr;
            if (!released && status == 0) return -4;
        }
        return status;
    }

    ~Kernel() { close(); }
};
}

extern "C" int mesh_warp_open(const void* image, void** out) noexcept {
    if (!image || !out) return -1;
    try {
        auto kernel = std::make_unique<Kernel>();
        const int status = kernel->open(image);
        if (status == 0) *out = kernel.release();
        return status;
    } catch (...) {
        return -5;
    }
}

extern "C" int mesh_warp_close(void* owner) noexcept {
    if (!owner) return -1;
    std::unique_ptr<Kernel> kernel(static_cast<Kernel*>(owner));
    return kernel->close();
}

extern "C" int mesh_warp_run(
    void* owner, const void* query, const void* key, const void* value_t,
    const void* key_tail, const void* value_tail, void* output,
    int heads, int queries, int keys, int mode, int paired, int pages, int pitch_words
) noexcept {
    if (!owner || !query || !key || !value_t || !output ||
        heads < 1 || heads > 24 || queries < 16 || queries > 4096 ||
        (queries % 16) || keys < 1 || mode < 0 || mode > 63) return -1;
    if (pages < 1 || pages > 8 || pitch_words != heads * queries * 64 + 256) return -1;
    if (pages > 1 && (!paired || queries != 1024)) return -1;
    if (keys > 4096 && (heads > 3 || queries > 1024 || keys > 13469 || mode != 21)) return -1;
    if (keys > 8192 ? (!key_tail || !value_tail) : (key_tail || value_tail)) return -1;
    if (paired) {
        if (paired != 1 || heads != 3 || queries > 1024 || mode != 21) return -1;
        const auto bits = reinterpret_cast<std::uintptr_t>(key) |
            reinterpret_cast<std::uintptr_t>(value_t) |
            reinterpret_cast<std::uintptr_t>(key_tail) |
            reinterpret_cast<std::uintptr_t>(value_tail);
        if (bits & 7) return -1;
    }
    try {
        auto* kernel = static_cast<Kernel*>(owner);
        auto stream = c10::cuda::getCurrentCUDAStream(0).stream();
        void* args[] = {&query, &key, &value_t, &key_tail, &value_tail, &output, &queries, &keys, &mode};
        const auto result = kernel->launch(
            paired ? kernel->paired : kernel->entry, queries/16, heads, pages, 32, 1, 1, 0, stream, args, nullptr);
        if (result != CUDA_SUCCESS) return result;
        return kernel->wait(stream);
    } catch (...) {
        return -5;
    }
}
