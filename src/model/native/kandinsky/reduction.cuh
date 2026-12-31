// SPDX-License-Identifier: MPL-2.0
// Native surface reduction. A fresh vertex-to-face index is built at
// each snapshot. No stale geometry or partially merged links survive.
namespace mesh_reduce {
using u64 = unsigned long long;
struct Task {
    int vertices, faces, edges, count;
    void* data[12];
    template<class T> __device__ T* ptr(int idx)const{return static_cast<T*>(data[idx]);}
    __device__ int end(int v,int slot)const{
        return v+1 < vertices ? ptr<int>(slot)[v+1] : 3*faces;
    }
};
static_assert(sizeof(Task)==112);
__device__ __forceinline__ int thread(){return blockIdx.x*blockDim.x+threadIdx.x;}
__device__ __forceinline__ int corner(int3 f,int i){return i==0?f.x:(i==1?f.y:f.z);}
__device__ __forceinline__ float3 diff(float3 p,float3 q){
    return make_float3(p.x-q.x,p.y-q.y,p.z-q.z);
}
__device__ __forceinline__ float3 unit(float3 p){
    float length2=p.x*p.x+p.y*p.y+p.z*p.z;
    if(!(length2>0.f) || !isfinite(length2))return make_float3(0.f,0.f,0.f);
    float w = rsqrtf(length2);
    return make_float3(p.x*w,p.y*w,p.z*w);
}
__device__ __forceinline__ float dot3(float3 a,float3 b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ __forceinline__ float3 cross3(float3 a,float3 b){
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ __forceinline__ float4 plane(float3 a,float3 b,float3 c){
    const float3 x=diff(b,a),y=diff(c,a);
    const float3 n=unit(cross3(unit(x),unit(y))),r=cross3(x,y);
    return make_float4(n.x,n.y,n.z,sqrtf(dot3(r,r)));
}
__device__ __forceinline__ void accumulate(double* q,float3 a,float3 b,float3 c){
    const double x=double(b.x)-a.x,y=double(b.y)-a.y,z=double(b.z)-a.z;
    const double i=double(c.x)-a.x,j=double(c.y)-a.y,k=double(c.z)-a.z;
    const double nx=y*k-z*j,ny=z*i-x*k,nz=x*j-y*i;
    const double inv=1./(sqrt(nx*nx+ny*ny+nz*nz)+1.e-12);
    const double u=nx*inv,v=ny*inv,w=nz*inv;
    const double d=-(u*((double(a.x)+b.x+c.x)/3.)+
                     v*((double(a.y)+b.y+c.y)/3.)+
                     w*((double(a.z)+b.z+c.z)/3.));
    q[0]+=u*u;q[1]+=u*v;q[2]+=u*w;
    q[3]+=v*v;q[4]+=v*w;q[5]+=w*w;
    q[6]+=d*u;q[7]+=d*v;q[8]+=d*w;q[9]+=d*d;
}
__device__ __forceinline__ bool solve(const double* q,float3& pos){
    const double d0=q[1]*q[4]-q[2]*q[3];
    const double d1=q[2]*q[1]-q[0]*q[4];
    const double d2=q[0]*q[3]-q[1]*q[1];
    if(fabs(d0*q[2]+d1*q[4]+d2*q[5])<1.e-4 || q[0]<=1.e-6)return false;
    const double a=sqrt(q[0]),b=q[1]/a,c=q[2]/a;
    const double t1=q[3]-b*b;
    if(t1<=1.e-6)return false;
    const double d=sqrt(t1),e=(q[4]-b*c)/d;
    const double t2=(q[5]-c*c)-e*e;
    if(t2<=1.e-6)return false;
    const double f=sqrt(t2);
    const double y0=-q[6]/a,y1=(-q[7]-b*y0)/d,y2=((-q[8]-c*y0)-e*y1)/f;
    const double z=y2/f,y=(y1-e*z)/d,x=((y0-b*y)-c*z)/a;
    pos=make_float3(float(x),float(y),float(z));
    return true;
}
// Near a flat patch the residual is much smaller than the four terms
// below. Keep the same multiply/add rounding for the solved point,
// endpoints and midpoint. Implicit contraction can vary between branches.
__device__ __forceinline__ double cost_row(double a,double b,double c,double x,double y,double z){
    return __fma_rn(c,z,__fma_rn(a,x,__dmul_rn(b,y)));
}
__device__ __forceinline__ float error(const double* q,float3 p){
    const double x=p.x,y=p.y,z=p.z;
    double cost=__fma_rn(2.,cost_row(q[6],q[7],q[8],x,y,z),q[9]);
    cost+=cost_row(x*q[0],x*q[1],x*q[2],x,y,z);
    cost+=cost_row(y*q[1],y*q[3],y*q[4],x,y,z);
    cost+=cost_row(z*q[2],z*q[4],z*q[5],x,y,z);
    return float(cost);
}
__device__ __forceinline__ float optimum(const double* q,float3 p,float3 r,float3& best){
    if(solve(q,best))return error(q,best);
    best=make_float3((p.x+r.x)*.5f,(p.y+r.y)*.5f,(p.z+r.z)*.5f);
    float a=error(q,p),b=error(q,r),mid=error(q,best);
    if(a<b && a<mid){best=p;return a;}
    if(b<a && b<mid){best=r;return b;}
    return mid;
}
__device__ __forceinline__ int owner(u64 code){return int(code>>32);}
__device__ __forceinline__ int other(u64 code){return int(code&0xffffffffu);}
__device__ __forceinline__ int count_common(int2 a,int2 b,const u64* ring){
    int same=0;
    int i=a.x,j=b.x;
    while(i<a.y && j<b.y){
        int x=other(ring[i]),y=other(ring[j]);
        same+=x==y;i+=x<=y;j+=y<=x;
    }
    return same;
}
__device__ __forceinline__ bool allowed(Task t,int index,float3 proposed,int first,int second,int& shared){
    const auto* pts=t.ptr<float3>(0);
    const auto* faces=t.ptr<int3>(1);
    const auto* order=t.ptr<int>(3);
    for(int row=t.ptr<int>(2)[index];row<t.end(index,2);++row){
        const int f=order[row];
        const int3 tri=faces[f];
        const int exclude=index==first?second:first;
        if(tri.x==exclude||tri.y==exclude||tri.z==exclude){
            shared+=int(index==first);
            continue;
        }
        const float3 a=tri.x==index?proposed:pts[tri.x];
        const float3 b=tri.y==index?proposed:pts[tri.y];
        const float3 c=tri.z==index?proposed:pts[tri.z];
        const float3 x=diff(b,a),y=diff(c,a);
        const float3 u=unit(x),v=unit(y),n=unit(cross3(u,v));
        const float4 old=t.ptr<float4>(4)[f];
        if(!(old.w>0.f && old.x*n.x+old.y*n.y+old.z*n.z>=.95f
             && fabsf(dot3(u,v))<=.999f))return false;
        const float3 normal=cross3(x,y);
        if(!(sqrtf(dot3(normal,normal))>=old.w*.001f))return false;
    }
    return true;
}
// Keys implement the total order on IEEE-754 costs, with the edge's
// stable lexicographic position breaking otherwise exact ties.
__device__ __forceinline__ u64 key(float value,int index){
    const u64 bits=(u64(__float_as_uint(value))<<32)|unsigned(index);
    return bits>>63 ? ~bits : bits^(1ull<<63);
}
}

extern "C" __global__ void mesh_reduce_counts(mesh_reduce::Task t){
    using namespace mesh_reduce;
    int i=thread(); if(i>=t.faces)return;
    const auto* p=t.ptr<float3>(0);
    int3 f=t.ptr<int3>(1)[i];
    if(unsigned(f.x)>=t.vertices||unsigned(f.y)>=t.vertices||unsigned(f.z)>=t.vertices||
       f.x==f.y||f.y==f.z||f.z==f.x){
        atomicAdd(t.ptr<int>(4),1);return;
    }
    for(int j=0;j<3;++j)atomicAdd(t.ptr<int>(2)+corner(f,j),1);
    t.ptr<float4>(3)[i]=plane(p[f.x],p[f.y],p[f.z]);
}

extern "C" __global__ void mesh_reduce_gather(mesh_reduce::Task t){
    using namespace mesh_reduce;
    int i=thread();if(i>=3*t.faces)return;
    const int v=t.ptr<int>(0)[i];
    int slot=atomicSub(t.ptr<int>(1)+v,1)-1;
    if(unsigned(slot)<3*t.faces)t.ptr<int>(2)[slot]=i/3;
}

// One thread per directed edge. Its first vertex has a bounded list
// of incident triangles, so no sort of the full edge array is needed.
extern "C" __global__ void mesh_reduce_boundary(mesh_reduce::Task t){
    using namespace mesh_reduce;
    const int i=thread();
    if(i>=3*t.faces)return;
    const int face=i/3, side=i%3;
    const auto* triangles=t.ptr<int3>(0);
    const int3 current=triangles[face];
    const int a=corner(current,side),b=corner(current,(side+1)%3);
    for(int j=t.ptr<int>(1)[a];j<t.end(a,1);++j){
        const int id=t.ptr<int>(2)[j];
        if(id==face)continue;
        const int3 other_face=triangles[id];
        if(b==other_face.x||b==other_face.y||b==other_face.z)return;
    }
    const int slot=atomicAdd(t.ptr<int>(3),1);
    if(slot<t.count)t.ptr<int2>(4)[slot]=make_int2(a,b);
}

extern "C" __global__ void mesh_reduce_rings(mesh_reduce::Task t){
    using namespace mesh_reduce;
    const int v=thread();if(v>=t.vertices)return;
    const auto* p=t.ptr<float3>(0);
    const auto* f=t.ptr<int3>(1);
    const int first=t.ptr<int>(2)[v],last=t.end(v,2);
    auto* incident=t.ptr<int>(3);
    auto* ring=t.ptr<u64>(4);
    int begin=first*2,end=begin;
    // Deterministic accumulation order despite the parallel scatter.
    if(t.count){
        for(int j=first+1;j<last;++j){
            int value=incident[j],k=j;
            while(k>first && incident[k-1]>value){incident[k]=incident[k-1];--k;}
            incident[k]=value;
        }
    }
    double quadric[10]={};
    for(int j=first;j<last;++j){
        const int3 face=f[incident[j]];
        if(t.count)accumulate(quadric,p[face.x],p[face.y],p[face.z]);
        for(int a=0;a<3;++a){
            const int n=corner(face,a);
            if(n==v)continue;
            int k=begin;
            while(k<end && other(ring[k])<n)++k;
            if(k<end && other(ring[k])==n)continue;
            for(int l=end;l>k;--l)ring[l]=ring[l-1];
            ring[k]=(u64(v)<<32)|unsigned(n);++end;
        }
    }
    if(t.count)for(int j=0;j<10;++j)t.ptr<double>(6)[10*v+j]=quadric[j];
    t.ptr<int2>(5)[v]=make_int2(begin,end);
    for(int j=begin;j<last*2;++j)t.ptr<bool>(7)[j]=j<end && v<other(ring[j]);
}

extern "C" __global__ void mesh_reduce_options(mesh_reduce::Task t){
    using namespace mesh_reduce;
    const int id=thread();if(id>=t.edges)return;
    const u64 arc=t.ptr<u64>(8)[id];
    const int a=owner(arc),b=other(arc);
    auto* ok=t.ptr<bool>(11);
    ok[id]=false;
    const int2* groups=t.ptr<int2>(6);
    if(count_common(groups[a],groups[b],t.ptr<u64>(5))!=2)return;
    const auto* q=t.ptr<double>(7);
    double merged[10];
    for(int j=0;j<10;++j)merged[j]=q[10*a+j]+q[10*b+j];
    float3 pos;
    const auto* p=t.ptr<float3>(0);
    const float cost=optimum(merged,p[a],p[b],pos);
    int shared=0;
    if(!isfinite(cost) || !isfinite(pos.x)||!isfinite(pos.y)||!isfinite(pos.z))return;
    // The neighbor intersection alone does not prove that exactly
    // two triangles would be removed (e.g. an open boundary).
    if(!allowed(t,a,pos,a,b,shared)||shared!=2||!allowed(t,b,pos,a,b,shared))return;
    const int valence=(t.end(a,2)-t.ptr<int>(2)[a])+(t.end(b,2)-t.ptr<int>(2)[b])-shared;
    const float weighted=cost*float(1+abs(valence-6));
    if(!isfinite(weighted))return;
    t.ptr<float3>(9)[id]=pos;
    t.ptr<float>(10)[id]=weighted;
    ok[id]=true;
}

namespace mesh_reduce {
// A proposal claims the union of the two one-rings. This includes
// both endpoints, since they are adjacent. Winners can commit together.
template<int phase> __device__ __forceinline__ void assess(Task t){
    int i=thread();if(i>=t.count)return;
    auto* active=t.ptr<int>(0);
    int id=active[i];if(unsigned(id)>=t.edges)return;
    u64 edge=t.ptr<u64>(1)[id];
    const auto* ring=t.ptr<u64>(2);
    const auto* span=t.ptr<int2>(3);
    const u64 score=key(t.ptr<float>(4)[id],id);
    auto* votes=t.ptr<u64>(5);
    auto* used=t.ptr<int>(6);
    if(phase==1){
        // The vote map is frozen for this wave.
        for(int side=0;side<2;++side){
            int2 run=span[side?other(edge):owner(edge)];
            for(int j=run.x;j<run.y;++j){
                if(votes[other(ring[j])]!=score)return;
            }
        }
    }
    for(int side=0;side<2;++side){
        int2 run=span[side?other(edge):owner(edge)];
        for(int j=run.x;j<run.y;++j){
            const int v=other(ring[j]);
            if(phase==0)atomicMin(votes+v,score);
            if(phase==1)used[v]=1;
            if(phase==2 && used[v]){active[i]=-1;return;}
        }
    }
    if(phase==1){
        // No live point data is read by competing proposals. The
        // proposal positions and quadrics all refer to this snapshot.
        const int a=owner(edge),b=other(edge);
        t.ptr<int>(7)[b]=a;
        t.ptr<float3>(8)[a]=t.ptr<float3>(9)[id];
        double* q=t.ptr<double>(10);
        for(int c=0;c<10;++c)q[10*a+c]+=q[10*b+c];
        active[i]=-1;
        atomicAdd(t.ptr<int>(11),1);
    }
}
}

extern "C" __global__ void mesh_reduce_vote(mesh_reduce::Task t){mesh_reduce::assess<0>(t);}
extern "C" __global__ void mesh_reduce_accept(mesh_reduce::Task t){mesh_reduce::assess<1>(t);}
extern "C" __global__ void mesh_reduce_filter(mesh_reduce::Task t){mesh_reduce::assess<2>(t);}

extern "C" __global__ void mesh_reduce_redirect(mesh_reduce::Task t){
    using namespace mesh_reduce;
    int i=thread();if(i>=t.faces)return;
    auto* faces=t.ptr<int3>(0);
    const auto* link=t.ptr<int>(1);
    const auto* ranks=t.ptr<int>(2);
    int3 tri=faces[i];
    int next[3];
    for(int j=0;j<3;++j){
        int old=corner(tri,j);
        const int dest=link[old]>=0?link[old]:old;
        next[j]=ranks[dest]-1;
    }
    faces[i]=make_int3(next[0],next[1],next[2]);
    t.ptr<bool>(3)[i]=(next[0]!=next[1]&&next[1]!=next[2]&&next[0]!=next[2]);
}
