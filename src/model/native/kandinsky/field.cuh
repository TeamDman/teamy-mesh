// SPDX-License-Identifier: MPL-2.0
// All integer positions are in the original normalized model frame.
// Corner codes use uint64 because a 2049-cubed lattice exceeds 2^33.
namespace mesh_field {
using u64 = unsigned long long;
struct Task {
    int side, length, points, corners;
    void* data[9];
    template <class T> __device__ T* ptr(int index) const {
        return static_cast<T*>(data[index]);
    }
    __device__ int step() const { return side == 1024 ? 2 : 1; }
    __device__ int edge() const { return side * step() + 1; }
    __device__ u64 extent() const { return u64(edge()) * edge() * edge(); }
};
static_assert(sizeof(Task) == 88);
__device__ __forceinline__ int3 unpack(u64 code,int side) {
    return make_int3(int(code/(side*side)),int(code/side%side),int(code%side));
}
__device__ __forceinline__ u64 pack(int3 xyz,int stride) {
    return (u64(xyz.x)*stride+xyz.y)*stride+xyz.z;
}
__device__ __forceinline__ int locate(u64 code,const unsigned* bits,const int* ranks){
    const auto index = code >> 5;
    const unsigned bit = 1u << (code & 31);
    const unsigned word = bits[index];
    if (!(word & bit)) return -1;
    return ranks[index] - __popc(word & (0u - bit));
}
__device__ __forceinline__ void set_bit(unsigned* dest,u64 key){
    atomicOr(dest+(key>>5),1u<<(key&31));
}
}

// Build independent packed point and corner maps. The two sides of an
// internal face share their corners, including even/odd detail queries.
extern "C" __global__ void mesh_mark_corners(mesh_field::Task t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=t.points)return;
    const int key = t.ptr<int>(0)[i];
    if(key<0 || key>=t.side*t.side*t.side)return;
    mesh_field::set_bit(t.ptr<unsigned>(1),key);
    const auto p=mesh_field::unpack(key,t.side);
    const int step=t.step();
    for(int x=0;x<=step;++x)for(int y=0;y<=step;++y)for(int z=0;z<=step;++z){
        int3 q=make_int3(step*p.x+x,step*p.y+y,step*p.z+z);
        mesh_field::set_bit(t.ptr<unsigned>(2),mesh_field::pack(q,t.edge()));
    }
}
extern "C" __global__ void mesh_count_words(mesh_field::Task t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i<t.length)t.ptr<int>(1)[i]=__popc(t.ptr<unsigned>(0)[i]);
}
extern "C" __global__ void mesh_expand_corners(mesh_field::Task t) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i>=t.length)return;
    unsigned word=t.ptr<unsigned>(0)[i];
    int first=t.ptr<int>(1)[i]-__popc(word);
    while(word&&first>=0&&first<t.corners){
        const auto code=mesh_field::u64(i)*32+__ffs(word)-1;
        t.ptr<mesh_field::u64>(2)[first++]=code;
        word&=word-1;
    }
}

// Interleave the position vector and axis-specific Fourier features.
// Each row has exactly 69 channels. All source position values and trig
// results come from a device-computed table in the trained FP16 format.
extern "C" __global__ void mesh_corner_embeddings(mesh_field::Task t) {
    const int lane=threadIdx.x%32;
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=t.length)return;
    const auto key=t.ptr<mesh_field::u64>(0)[row];
    if(key>=t.extent())return;
    int3 q=mesh_field::unpack(key,t.edge());
    const int factor=2048/(t.edge()-1);
    auto* output=t.ptr<__half>(2)+row*69;
    for(int axis=0;axis<3;axis++) {
        const int pos=(axis==0?q.x:axis==1?q.y:q.z)*factor;
        if(lane==0)output[axis]=__float2half_rn(float(pos)*(1.f/1024.f)-1.f);
        if(lane<22)output[3+22*axis+lane]=t.ptr<__half>(1)[22*pos+lane];
    }
}

// A bounded keypoint offset lies within a radius just under sqrt(27).
// The 39 learned channels use XYZ, 15 sine/cosine pairs, distance,
// squared distance and four zeros. The easing is C1 at both endpoints.
extern "C" __global__ void mesh_relative_embeddings(mesh_field::Task t){
    const int row=blockIdx.x, column=threadIdx.x;
    __shared__ float basis[35];
    if(column==0){
        const auto offset=mesh_field::unpack(row,11);
        const float radius=static_cast<float>(3.0*(1.-1.e-6)*1.7320508075688772/t.side);
        const float band=0.1f*radius;
        const float start=radius-band;
        const float scale=static_cast<float>(t.side/1.7320508075688772);
        for(int axis=0;axis<3;++axis){
            const int distance=(axis==0?offset.x:axis==1?offset.y:offset.z)-5;
            float delta=float(distance)/t.side;
            if(fabsf(delta)>start){
                const float z=fminf(1.f,(fabsf(delta)-start)/band);
                const float eased=z*(1.f+z-z*z);
                delta=copysignf(start+band*eased,delta);
            }
            basis[axis]=delta*scale;
            for(int k=0;k<5;++k) {
                const int j=3+10*axis+2*k;
                sincosf(basis[axis]*(1<<k),&basis[j],&basis[j+1]);
            }
        }
        basis[34]=basis[0]*basis[0]+basis[1]*basis[1]+basis[2]*basis[2];
        basis[33]=sqrtf(basis[34]);
    }
    __syncthreads();
    const int head=column%96/24, channel=column%24, slot=column/96;
    const auto* w=t.ptr<__half>(0)+(head*3+slot)*39*24+channel;
    float sum=0;
    #pragma unroll
    for(int j=0;j<35;++j)sum=__fmaf_rn(__half2float(w[j*24]),basis[j],sum);
    t.ptr<__half>(1)[288*row+column]=__float2half_rn(sum);
}

// One warp runs four independent attention heads of 24 channels.
// A fixed distance-then-XYZ stencil selects at most 32 active neighbors.
#include "coarse_tree.cuh"
// Descending feature row order fixes the order of softmax accumulation.
namespace mesh_field {
__device__ __forceinline__ int order_descending(int id,int lane) {
    #pragma unroll
    for(int k=2;k<=32;k*=2){
        #pragma unroll
        for(int span=k/2;span;span/=2){
            const int other=__shfl_xor_sync(0xffffffff,id,span);
            const bool larger=((lane&span)!=0)==((lane&k)!=0);
            id=larger?max(id,other):min(id,other);
        }
    }
    return id;
}
__device__ __forceinline__ int nearest(Task t,int3 query,int lane,int* ids,int& count){
    if(t.side==512){
        const int id=mesh_coarse::find(t,query,lane,ids,count);
        return order_descending(id,lane);
    }
    const int parity=4*(query.x&1)+2*(query.y&1)+(query.z&1);
    auto* offsets=t.ptr<char4>(3)+parity*96;
    count=0;
    for(int group=0;group<3&&count<32;++group){
        const auto shift=offsets[group*32+lane];
        int3 p=make_int3(query.x/2+shift.x,query.y/2+shift.y,query.z/2+shift.z);
        int candidate=-1;
        if(shift.w && p.x>=0 && p.y>=0 && p.z>=0 && p.x<t.side && p.y<t.side && p.z<t.side){
            const int key=(p.x*t.side+p.y)*t.side+p.z;
            candidate=mesh_grid::locate(key,t.ptr<unsigned>(1),t.ptr<int>(2))-1;
            if(candidate>=t.points)candidate=-1;
        }
        unsigned selected=__ballot_sync(0xffffffff,candidate>=0);
        const int index=count+__popc(selected & ((1u<<lane)-1));
        if(index<32 && candidate>=0)ids[index]=candidate;
        count+=__popc(selected);
    }
    __syncwarp();
    count=min(32,count);
    return order_descending(lane<count?ids[lane]:-1,lane);
}
}
extern "C" __global__ void mesh_field_attention(mesh_field::Task t){
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int row=blockIdx.x*4+warp;
    if(row>=t.length)return;
    const auto corner=t.ptr<mesh_field::u64>(0)[row];
    if(corner>=t.extent())return;
    int3 xyz=mesh_field::unpack(corner,t.edge());
    if(t.side==512){xyz.x*=2;xyz.y*=2;xyz.z*=2;}
    __shared__ int ids[4][32];
    int count;
    const int match=mesh_field::nearest(t,xyz,lane,ids[warp],count);
    int address=0;
    if(match>=0){
        const int key=t.ptr<int>(4)[match];
        const int a=2*(key/(t.side*t.side))+6-xyz.x;
        const int b=2*((key/t.side)%t.side)+6-xyz.y;
        const int c=2*(key%t.side)+6-xyz.z;
        if(a>=0&&a<11&&b>=0&&b<11&&c>=0&&c<11)address=(11*a+b)*11+c;
    }
    const int channel=24*(lane/8)+lane%8;
    const auto* query=t.ptr<__half>(5)+row*96+channel;
    float sums[3]={},q[3];
    #pragma unroll
    for(int j=0;j<3;++j)q[j]=__half2float(query[j*8]);
    float largest=-1.e30f,weight=0;
    #pragma unroll 1
    for(int j=0;j<count;++j){
        const int neighbor=__shfl_sync(0xffffffff,match,j);
        const int relative=__shfl_sync(0xffffffff,address,j);
        const auto* kv=t.ptr<__half>(6)+size_t(neighbor)*192+channel;
        const auto* emb=t.ptr<__half>(7)+relative*288+channel;
        float dot[3],content[3];
        #pragma unroll
        for(int piece=0;piece<3;++piece){
            const int d=8*piece;
            const float query_component=q[piece]+__half2float(emb[d]);
            const float key=__half2float(kv[d])+__half2float(emb[d+96]);
            dot[piece]=__fmul_rn(query_component,key);
            content[piece]=__half2float(kv[96+d])+__half2float(emb[192+d]);
        }
        float score=(dot[0]+dot[2])+dot[1];
        #pragma unroll
        for(int mask=4;mask>0;mask>>=1)score+=__shfl_down_sync(0xffffffff,score,mask,8);
        score=__shfl_sync(0xffffffff,score,0,8)*rsqrtf(24.f);
        const float best=fmaxf(largest,score);
        const float old=expf(largest-best),current=expf(score-best);
        largest=best;
        weight=__fmaf_rn(weight,old,current);
        #pragma unroll
        for(int j=0;j<3;++j)sums[j]=__fmaf_rn(current,content[j],__fmul_rn(sums[j],old));
    }
    // The immediately following linear projection consumes FP16.
    __half* dst=t.ptr<__half>(8)+row*96+channel;
    const float reciprocal=count?(1.f/fmaxf(weight,1.e-12f)):0.f;
    #pragma unroll
    for(int i=0;i<3;++i)dst[i*8]=__float2half_rn(sums[i]*reciprocal);
}
