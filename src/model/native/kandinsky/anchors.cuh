// SPDX-License-Identifier: MPL-2.0
// Triangle-box separating axes for the trained 128^3 anchor lattice.
namespace mesh_anchors {
__device__ __forceinline__ float3 minus3(float3 a,float3 b){
    return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
}
__device__ __forceinline__ float inner(float3 a,float3 b){
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
__device__ __forceinline__ float3 normal(float3 a,float3 b){
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ __forceinline__ float radius(float3 n,float3 halfwidth){
    return inner(make_float3(fabsf(n.x),fabsf(n.y),fabsf(n.z)),halfwidth);
}
__device__ __forceinline__ bool separated(float3 n,float3 box,float3 u,float3 v,float3 w){
    if(sqrtf(inner(n,n))<1.e-8f)return false;
    float a=inner(u,n),b=inner(v,n),c=inner(w,n);
    float d=radius(n,box);
    return fminf(fminf(a,b),c)>d || fmaxf(fmaxf(a,b),c)<-d;
}
__device__ __forceinline__ float3 outside(int x,int y,int z,float delta){
    return make_float3(x*(1.f/128.f)+delta,y*(1.f/128.f)+delta,z*(1.f/128.f)+delta);
}
__device__ __forceinline__ int cell(float value){
    return max(0,min(127,__float2int_rd(value*128.f)));
}
__device__ __forceinline__ int3 cell3(float3 p){
    return make_int3(cell(p.x),cell(p.y),cell(p.z));
}
__device__ __forceinline__ bool hit(float3 a,float3 b,float3 c,float3 lo,float3 hi,int x,int y,int z){
    const float margin=1.e-6f;
    float3 left=outside(x,y,z,-margin);
    float3 right=outside(x+1,y+1,z+1,margin);
    if(lo.x>right.x || lo.y>right.y || lo.z>right.z ||
       hi.x<left.x || hi.y<left.y || hi.z<left.z)return false;
    float3 center=make_float3((left.x+right.x)*.5f,(left.y+right.y)*.5f,(left.z+right.z)*.5f);
    float3 box=minus3(right,center);
    float3 u=minus3(a,center),v=minus3(b,center),w=minus3(c,center);
    float3 basis[]={make_float3(1,0,0),make_float3(0,1,0),make_float3(0,0,1)};
    float3 edge[]={minus3(v,u),minus3(w,v),minus3(u,w)};
    const float3 plane=normal(edge[0],edge[1]);
    if(fabsf(inner(plane,u))>radius(plane,box) || separated(plane,box,u,v,w))return false;
    #pragma unroll
    for(int k=0;k<3;k++){
        if(separated(basis[k],box,u,v,w))return false;
        #pragma unroll
        for(int j=0;j<3;j++)if(separated(normal(edge[k],basis[j]),box,u,v,w))return false;
    }
    return true;
}
}

extern "C" __global__ void mesh_anchors_triangles(mesh_field::Task t) {
    using namespace mesh_anchors;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=t.length)return;
    auto p=t.ptr<float3>(0)+3*i;
    float3 a=p[0],b=p[1],c=p[2];
    float3 lo=make_float3(fminf(a.x,fminf(b.x,c.x)),fminf(a.y,fminf(b.y,c.y)),fminf(a.z,fminf(b.z,c.z)));
    float3 hi=make_float3(fmaxf(a.x,fmaxf(b.x,c.x)),fmaxf(a.y,fmaxf(b.y,c.y)),fmaxf(a.z,fmaxf(b.z,c.z)));
    const float d=1.e-6f;
    int3 begin=cell3(make_float3(lo.x-d,lo.y-d,lo.z-d));
    int3 end=cell3(make_float3(hi.x+d,hi.y+d,hi.z+d));
    // A genuine coarse MC face spans a single source cell. Reject
    // pathological untrusted checkpoint geometry before a long kernel.
    if((end.x-begin.x+1)*(end.y-begin.y+1)*(end.z-begin.z+1)>4096){
        atomicAdd(t.ptr<int>(2),1);
        return;
    }
    for(int x=begin.x;x<=end.x;x++)
        for(int y=begin.y;y<=end.y;y++)
            for(int z=begin.z;z<=end.z;z++)
                if(hit(a,b,c,lo,hi,x,y,z))atomicExch(t.ptr<int>(1)+(x*128+y)*128+z,1);
}
extern "C" __global__ void mesh_anchors_points(mesh_field::Task t) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=t.length)return;
    auto p=mesh_anchors::cell3(t.ptr<float3>(0)[i]);
    atomicExch(t.ptr<int>(1)+(p.x*128+p.y)*128+p.z,1);
}
