// SPDX-License-Identifier: MPL-2.0
// Marching cubes in XYZ lattice order. A positive (corner, axis) pair
// represents a vertex shared by all incident cells. Rank in this bitset
// is the lexicographic rank of the pair of endpoint IDs.
namespace mesh_surface {
using namespace mesh_field;
__device__ __forceinline__ float iso(const Task& t) {
    return t.side==512 ? 0.f : .2f;
}
__device__ __forceinline__ int cube_order(int vertex){
    int ring = vertex & 3;
    return ((ring==1 || ring==2) ? 4 : 0) + (ring<2 ? 2 : 0) + (vertex>>2);
}
__device__ __forceinline__ int ring_start(int edge){
    return edge<8 ? edge : edge-8;
}
__device__ __forceinline__ int ring_end(int edge){
    return edge<8 ? ((edge+1)&3)+(edge&4) : edge-4;
}
__device__ __forceinline__ u64 step(int axis,int edge){
    return axis==0 ? 1 : (axis==1 ? edge : edge*edge);
}
__device__ __forceinline__ int corner_id(Task t,int3 base,int order,int offset){
    int3 corner=make_int3(base.x+(order>>2),base.y+((order>>1)&1),base.z+(order&1));
    return locate(pack(corner,t.edge()),t.ptr<unsigned>(offset),t.ptr<int>(offset+1));
}
__device__ __forceinline__ int edge_id(int e,const int* corners){
    int a=cube_order(ring_start(e));
    int b=cube_order(ring_end(e));
    return 3*min(corners[a],corners[b])+__ffs(a^b)-1;
}
__device__ __forceinline__ bool absent(int3 p,int axis,int dir,int side,const unsigned* bits){
    if(axis==0)p.z+=dir;
    else if(axis==1)p.y+=dir;
    else p.x+=dir;
    if(unsigned(p.x)>=side || unsigned(p.y)>=side || unsigned(p.z)>=side)return true;
    u64 code=pack(p,side);
    return !(bits[code>>5] & (1u<<(code&31)));
}
__device__ __forceinline__ void exposed(Task t,int3 macro,int3 p,int signs){
    for(int axis=0;axis<3;axis++){
        const int one = axis==0 ? 0xaa : (axis==1 ? 0xcc : 0xf0);
        const int coord=axis==0?p.z:(axis==1?p.y:p.x);
        for(int dir=-1;dir<=1;dir+=2){
            if(t.step()==2 && ((coord&1)!=(dir>0)))continue;
            const int mask=dir>0 ? one : (255^one);
            if((signs&mask) && (signs&mask)!=mask && absent(macro,axis,dir,t.side,t.ptr<unsigned>(6))){
                const int index=atomicAdd(t.ptr<int>(7)+1,1);
                int3 missing=p;
                if(axis==0)missing.z+=dir;
                else if(axis==1)missing.y+=dir;
                else missing.x+=dir;
                if(unsigned(coord+dir)>=t.edge()-1){atomicAdd(t.ptr<int>(7)+2,1);continue;}
                if(unsigned(index)<4096)t.ptr<u64>(8)[index]=pack(missing,t.edge()-1);
            }
        }
    }
}
}

extern "C" __global__ void mesh_surface_cases(mesh_field::Task t){
    using namespace mesh_surface;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=t.length)return;
    const int scale=t.step();
    const int n=scale*scale*scale;
    auto macro=unpack(t.ptr<int>(0)[i/n],t.side);
    const int b=i%n;
    auto p=make_int3(macro.x*scale+b/4,macro.y*scale+(b/2)%2,macro.z*scale+(b&1));
    int ids[8], signs=0, table_index=0;
    #pragma unroll
    for(int j=0;j<8;++j){
        int id=corner_id(t,p,j,1);
        if(unsigned(id)>=t.corners){atomicAdd(t.ptr<int>(7),1);return;}
        ids[j]=id;
        if(t.ptr<float>(3)[id]<iso(t))signs|=1<<j;
    }
    if(signs==0 || signs==255)return;
    #pragma unroll
    for(int j=0;j<8;++j)table_index|=((signs>>cube_order(j))&1)<<j;
    #pragma unroll
    for(int e=0;e<12;e++){
        if(((table_index>>ring_start(e))^(table_index>>ring_end(e)))&1)
            set_bit(t.ptr<unsigned>(4),edge_id(e,ids));
    }
    exposed(t,macro,p,signs);
    t.ptr<u64>(5)[i]=(pack(p,t.edge()-1)<<8)|table_index;
}

extern "C" __global__ void mesh_surface_counts(mesh_field::Task t){
    using namespace mesh_surface;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=t.length)return;
    const u64 row=t.ptr<u64>(1)[t.ptr<u64>(0)[i]&255];
    int count=0;
    for(int k=0;k<5;k++)count+=((row>>(12*k))&15)!=15;
    t.ptr<int>(2)[i]=count;
}

extern "C" __global__ void mesh_surface_positions(mesh_field::Task t){
    using namespace mesh_surface;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=t.length)return;
    const auto code=t.ptr<u64>(0)[i];
    for(int a=0;a<3;++a){
        const int v=locate(i*3+a,t.ptr<unsigned>(4),t.ptr<int>(5));
        if(v<0)continue;
        if(v>=t.points){atomicAdd(t.ptr<int>(7),1);continue;}
        const auto end=code+step(a,t.edge());
        if(end>=t.extent()){atomicAdd(t.ptr<int>(7),1);continue;}
        const int j=locate(end,t.ptr<unsigned>(1),t.ptr<int>(2));
        if(unsigned(j)>=t.corners){atomicAdd(t.ptr<int>(7),1);continue;}
        const double lo=t.ptr<float>(3)[i], hi=t.ptr<float>(3)[j];
        const double w=fabs(lo-hi)>1e-12 ? fmin(1.,fmax(0.,(lo-iso(t))/(lo-hi))) : .5;
        const auto xyz=unpack(code,t.edge());
        const double s=2./(t.edge()-1);
        float3 pos=make_float3(float((xyz.x+(a==2?w:0.))*s-1.),
                               float((xyz.y+(a==1?w:0.))*s-1.),
                               float((xyz.z+(a==0?w:0.))*s-1.));
        t.ptr<float3>(6)[v]=pos;
    }
}

extern "C" __global__ void mesh_surface_faces(mesh_field::Task t){
    using namespace mesh_surface;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=t.length)return;
    const auto cell=t.ptr<u64>(0)[i];
    const int3 p=unpack(cell>>8,t.edge()-1);
    int ids[8];
    #pragma unroll
    for(int j=0;j<8;++j){
        ids[j]=corner_id(t,p,j,1);
        if(unsigned(ids[j])>=t.corners){atomicAdd(t.ptr<int>(8),1);return;}
    }
    int begin=i==0?0:t.ptr<int>(5)[i-1];
    int end=t.ptr<int>(5)[i];
    if(begin<0 || end>t.points || end-begin>5){atomicAdd(t.ptr<int>(8),1);return;}
    auto row=t.ptr<u64>(6)[cell&255];
    for(int j=begin*3;j<end*3;++j){
        int e=row&15;
        if(e>11){atomicAdd(t.ptr<int>(8),1);return;}
        t.ptr<int>(7)[j]=locate(edge_id(e,ids),t.ptr<unsigned>(3),t.ptr<int>(4));
        row>>=4;
    }
}
