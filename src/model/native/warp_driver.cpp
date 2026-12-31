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

extern "C" int mesh_geometry_run(
    void* owner, const void* first, const void* second, void* result,
    int groups, int heads, int width, int pitch, int mode) noexcept {
    if (!owner || !first || !result || mode < 0 || mode > 4 ||
        groups < 1 || groups > ((heads==1 && width<=192 && pitch<=384)?3145728:262144) || int64_t(groups) * pitch > INT32_MAX || heads < 1 || heads > 24 ||
        width < 8 || width % 8 != 0 || width > (mode == 2 ? 8192 : 2048) ||
        pitch < heads * width || pitch > 32768 ||
        ((mode >= 2) != (second != nullptr))) return -1;
    try {
        auto* kernel = static_cast<Kernel*>(owner);
        auto stream = c10::cuda::getCurrentCUDAStream(0).stream();
        CUfunction op = nullptr;
        const auto found = kernel->lookup(&op, kernel->module, "mesh_geometry_rows");
        if (found != CUDA_SUCCESS) return found;
        void* args[] = { &first, &second, &result, &groups, &heads, &width, &pitch, &mode };
        const int count = groups * heads;
        const int blocks = mode == 2 || width > 256 ? count : (count + 7) / 8;
        const auto status = kernel->launch(op, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
        if (status != CUDA_SUCCESS) return status;
        return kernel->wait(stream);
    } catch (...) {
        return -5;
    }
}

// The typed Rust reduction wrappers own all buffers. The packet is
// copied here by value and the stream completes before control returns.
extern "C" int mesh_reduce_run(void* owner,int op,const void* packet,int bytes) noexcept {
    struct Packet { int vertices, faces, edges, count; void* data[12]; };
    static_assert(sizeof(Packet)==112);
    if(!owner || !packet || bytes!=sizeof(Packet) || op<0 || op>9)return -1;
    Packet args=*static_cast<const Packet*>(packet);
    if(args.vertices<3||args.vertices>30000000||args.faces<1||args.faces>60000000||
       args.edges<0||args.edges>args.faces*3||args.count<0||args.count>(op==8?8192:args.faces*3))return -1;
    if(op==8 && args.edges<1)return -1;
    if(op==9 && (args.count<1 || args.count>1048576))return -1;
    const char* names[]={"mesh_reduce_counts","mesh_reduce_gather","mesh_reduce_rings",
        "mesh_reduce_options","mesh_reduce_vote","mesh_reduce_accept","mesh_reduce_filter",
        "mesh_reduce_redirect","mesh_orientation_trace","mesh_reduce_boundary"};
    const int required[]={5,3,8,12,7,12,7,4,10,5};
    int tasks[]={args.faces,args.faces*3,args.vertices,args.edges,
        args.count,args.count,args.count,args.faces,args.count,args.faces*3};
    if(tasks[op]<1 || (op==2&&args.count>1) || (op>=4&&op<=6&&args.count>args.edges))return -1;
    for(int slot=0;slot<required[op];++slot)if(!args.data[slot])return -1;
    try {
        auto* kernel=static_cast<Kernel*>(owner);
        auto stream=c10::cuda::getCurrentCUDAStream(0).stream();
        CUfunction fn=nullptr;
        auto found=kernel->lookup(&fn,kernel->module,names[op]);
        if(found!=CUDA_SUCCESS)return found;
        void* params[]={&args};
        auto status=kernel->launch(fn,(tasks[op]+127)/128,1,1,128,1,1,0,stream,params,nullptr);
        if(status!=CUDA_SUCCESS)return status;
        return kernel->wait(stream);
    }catch(...){return -5;}
}

// The Rust tensor descriptor and the CUDA packet share four int32s
// followed by nine pointer slots. Only the listed internal kernels are valid.
extern "C" int mesh_geometry_field_run(void* owner, int operation, const void* packet, int bytes) noexcept {
    struct Packet { int side, items, points, corners; void* data[9]; };
    static_assert(sizeof(Packet)==88);
    if (!owner || !packet || bytes!=sizeof(Packet)) return -1;
    const auto* sent=static_cast<const Packet*>(packet);
    Packet args=*sent;
    const bool anchors=operation==10 || operation==11;
    const bool valid_size=operation==12 ? (args.side==96 || args.side==192 || args.side==384)
        : (anchors ? args.side==128 : (args.side==512 || args.side==1024));
    if (!valid_size || args.items<=0 ||
        args.items>300000000 || args.points<=0 || args.points>((operation==8 || operation==9) ? 60000000 : 12000000) ||
        args.corners<0 || args.corners>180000000) return -1;
    const char* name=nullptr;
    int lanes=256, threads=args.items, required=0;
    switch(operation){
        case 0: name="mesh_mark_corners"; threads=args.points; required=3; break;
        case 1: name="mesh_count_words"; required=2; break;
        case 2: name="mesh_expand_corners"; required=3; break;
        case 3: if(args.items>(args.side==512?3145728:262144))return -1;
            name="mesh_corner_embeddings";threads=args.items*32;required=3;break;
        case 4: name="mesh_relative_embeddings";lanes=288;threads=1331*lanes;required=2;break;
        case 5: if(args.items>(args.side==512?3145728:262144))return -1;
            name="mesh_field_attention";threads=args.items*32;lanes=128;required=9;break;
        case 6: if(args.items!=args.points*(args.side==512?1:8))return -1;
            name="mesh_surface_cases";required=9;break;
        case 7: name="mesh_surface_counts";required=3;break;
        case 8: if(args.items!=args.corners)return -1;
            name="mesh_surface_positions";required=8;break;
        case 9: name="mesh_surface_faces";required=9;break;
        case 10: if(args.items>65536)return -1;
            name="mesh_anchors_triangles";required=3;break;
        case 11: if(args.items>1048576)return -1;
            name="mesh_anchors_points";required=2;break;
        case 12: if(args.items>65536)return -1;
            name="mesh_sparse_conv";required=5;lanes=128;
            threads=((args.items+31)/32)*args.side;break;
        default:return -1;
    }
    for(int p=0;p<required;++p)if(!args.data[p])return -1;
    try {
        auto* kernel=static_cast<Kernel*>(owner);
        auto stream=c10::cuda::getCurrentCUDAStream(0).stream();
        CUfunction fn=nullptr;
        auto found=kernel->lookup(&fn,kernel->module,name);
        if(found!=CUDA_SUCCESS)return found;
        void* params[]={&args};
        const auto status=kernel->launch(fn,(threads+lanes-1)/lanes,1,1,lanes,1,1,0,stream,params,nullptr);
        if(status!=CUDA_SUCCESS)return status;
        return kernel->wait(stream);
    } catch (...) {
        return -5;
    }
}

extern "C" int mesh_geometry_grid_run(
    void* owner, int op, int side, int count, int cells, int width,
    const void* keys, const void* occupied, void* mask, const void* rank,
    const void* values, void* output) noexcept {
    if (!owner || !mask || (side != 128 && side != 256 && side != 512 && side != 1024) ||
        op < 0 || op > 4 || count < 0 || count > 20000000 || cells < 0 || cells > 20000000 ||
        (op != 0 && !output) || (op >= 2 && (!rank || !cells)) ||
        ((op == 0 || op == 4) && (!occupied || !keys || !count)) ||
        (op == 3 && !keys) ||
        (op == 4 && (!values || (width != 96 && width != 192 && width != 384) ||
            count > 32768 || int64_t(cells) * width > INT32_MAX))) return -1;
    int threads = (side * side * side) / 32;
    if (op == 0) threads = count * 8;
    if (op == 3) threads = cells * 27;
    if (op == 4) threads = count * 8 * 32;
    try {
        auto* kernel = static_cast<Kernel*>(owner);
        auto stream = c10::cuda::getCurrentCUDAStream(0).stream();
        CUfunction fn = nullptr;
        const auto found = kernel->lookup(&fn, kernel->module, "mesh_geometry_grid");
        if (found != CUDA_SUCCESS) return found;
        void* args[] = {&op, &side, &count, &cells, &width, &keys, &occupied, &mask,
                       &rank, &values, &output};
        const auto status = kernel->launch(fn, (threads+255)/256, 1, 1, 256, 1, 1,
                                           0, stream, args, nullptr);
        if (status != CUDA_SUCCESS) return status;
        return kernel->wait(stream);
    } catch (...) {
        return -5;
    }
}

extern "C" int mesh_geometry_rotate_run(
    void* owner, const void* input, const void* cosines, const void* sines,
    void* result, int tokens, int axes, int pairs) noexcept {
    if (!owner || !input || !cosines || !sines || !result ||
        tokens < 1 || tokens > (pairs == 8 ? 262144 : 32768) || (axes != 2 && axes != 3) ||
        (pairs != 8 && pairs != 16 && pairs != 24) || (pairs == 8 && axes != 3)) return -1;
    try {
        auto* kernel = static_cast<Kernel*>(owner);
        auto stream = c10::cuda::getCurrentCUDAStream(0).stream();
        CUfunction op = nullptr;
        const auto found = kernel->lookup(&op, kernel->module, "mesh_geometry_rotate");
        if (found != CUDA_SUCCESS) return found;
        void* args[] = {&input, &cosines, &sines, &result, &tokens, &axes, &pairs};
        const int count = tokens * (pairs == 8 ? 16 : 12) * axes * pairs;
        const auto status = kernel->launch(op, (count + 255) / 256, 1, 1,
                                           256, 1, 1, 0, stream, args, nullptr);
        if (status != CUDA_SUCCESS) return status;
        return kernel->wait(stream);
    } catch (...) {
        return -5;
    }
}
