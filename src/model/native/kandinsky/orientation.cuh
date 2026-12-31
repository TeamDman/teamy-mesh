// SPDX-License-Identifier: MPL-2.0
// Two-sided visibility for Kandinsky3D's pinned one-bounce policy.
// A balanced preorder tree on the CPU supplies escape indices. Each CUDA
// lane traverses that immutable tree without allocating a traversal stack.
// See reference/kandinsky/NOTICES.md for the geometric reference.
namespace mesh_orientation {
using mesh_reduce::Task;
using D = double3;
__device__ inline D expand(float3 p){return make_double3(p.x,p.y,p.z);}
__device__ inline D add(D a,D b){return make_double3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ inline D sub(D a,D b){return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ inline D mul(D a,double s){return make_double3(a.x*s,a.y*s,a.z*s);}
__device__ inline D div3(D a,double s){return make_double3(a.x/s,a.y/s,a.z/s);}
__device__ inline double inner(D a,D b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline D cross3(D a,D b){
    return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ inline double norm(D a){return sqrt(inner(a,a));}
__device__ inline D unit(D v){
    double s=norm(v);
    return s>0.?div3(v,s):make_double3(0.,0.,0.);
}
__device__ inline double coord(D p,int axis){
    return axis==0?p.x:(axis==1?p.y:p.z);
}
struct Ray{D p,d;};
struct Projector {
    int u,v,w;
    double sx,sy,sz;
    __device__ explicit Projector(D d){
        w=fabs(d.x)>=fabs(d.y)?0:1;
        if(fabs(d.z)>fabs(coord(d,w)))w=2;
        bool forward=coord(d,w)>0.;
        u=(w+(forward?1:2))%3;
        v=(w+(forward?2:1))%3;
        sz=1./coord(d,w);
        sx=coord(d,u)*sz;
        sy=coord(d,v)*sz;
    }
    __device__ D apply(D delta)const{
        double z=coord(delta,w);
        return make_double3(coord(delta,u)-sx*z,coord(delta,v)-sy*z,z*sz);
    }
};
__device__ inline double area(D a,D b){return a.x*b.y-a.y*b.x;}
__device__ inline double span(D a){return fmax(fabs(a.x),fabs(a.y));}
// Project a triangle into the plane normal to the dominant ray direction.
// Signed sub-areas give barycentric weights and a shared-edge test.
__device__ inline bool closer(Projector projection,D origin,const float3* tri,double& depth){
    const D a=projection.apply(sub(expand(tri[0]),origin));
    const D b=projection.apply(sub(expand(tri[1]),origin));
    const D c=projection.apply(sub(expand(tri[2]),origin));
    const double x=area(c,b), y=area(a,c), z=area(b,a);
    if(fmin(x,fmin(y,z))<0. && fmax(x,fmax(y,z))>0.)return false;
    const double extent=fmax(span(a),fmax(span(b),span(c)));
    const double total=x+y+z;
    if(fabs(total)<fmax(1.e-24,extent*extent*1.e-12))return false;
    const double t=(x*a.z+y*b.z+z*c.z)/total;
    if(!(t>=1.e-15 && t<depth))return false;
    depth=t;
    return true;
}
__device__ inline bool interval(double p,double d,double lo,double hi,double& near_t,double& far_t){
    lo-=1.e-12;
    hi+=1.e-12;
    if(d==0.)return p>=lo && p<=hi;
    double inv=1./d;
    const double a=(lo-p)*inv,b=(hi-p)*inv;
    near_t=fmax(near_t,fmin(a,b));
    far_t=fmin(far_t,fmax(a,b));
    return near_t<=far_t;
}
__device__ inline bool crosses(Ray ray,const float3* bounds,double limit){
    double start=0.;
    const float3 lo=bounds[0],hi=bounds[1];
    return interval(ray.p.x,ray.d.x,lo.x,hi.x,start,limit)
        && interval(ray.p.y,ray.d.y,lo.y,hi.y,start,limit)
        && interval(ray.p.z,ray.d.z,lo.z,hi.z,start,limit);
}
__device__ inline int hit(Task t,Ray r,int exclude,double& limit,bool nearest){
    Projector projection(r.d);
    const auto* bounds=t.ptr<float3>(0);
    const auto* nodes=t.ptr<int3>(1);
    const auto* sorted=t.ptr<int>(2);
    const auto* tri=t.ptr<float3>(3);
    int selected=-1,visits=0;
    for(int node=0;node<t.edges;){
        const int3 index=nodes[node];
        if(++visits>16384 || index.x<=node || index.x>t.edges){
            atomicExch(t.ptr<int>(9),1);
            return -1;
        }
        if(!crosses(r,bounds+node*2,limit)){node=index.x; continue;}
        ++node;
        if(index.x!=node)continue;
        for(int k=index.y;k<index.z;++k){
            int face=sorted[k];
            if(face!=exclude && closer(projection,r.p,tri+3*face,limit)){
                if(!nearest)return face;
                selected=face;
            }
        }
    }
    return selected;
}
__device__ inline Ray bounce(const float3* tri,Ray r,double depth,double offset){
    const D a=expand(tri[0]),b=expand(tri[1]),c=expand(tri[2]);
    D n=cross3(sub(b,a),sub(c,a));
    n=norm(n)>1.e-30?unit(n):make_double3(0.,0.,1.);
    if(inner(n,r.d)>0.)n=mul(n,-1.);
    const D outgoing=unit(sub(r.d,mul(n,2.*inner(r.d,n))));
    const D point=add(r.p,mul(r.d,depth));
    const D inside=add(add(mul(a,.5),mul(b,.375)),mul(c,.125));
    D tangent=sub(inside,point);
    tangent=sub(tangent,mul(n,inner(tangent,n)));
    D origin=add(point,mul(n,offset));
    if(norm(tangent)>1.e-15)origin=add(origin,mul(unit(tangent),offset*.001));
    return Ray{origin,outgoing};
}
}

extern "C" __global__ void mesh_orientation_trace(mesh_reduce::Task t){
    using namespace mesh_orientation;
    int i=mesh_reduce::thread();
    if(i>=t.count)return;
    Ray r={expand(t.ptr<float3>(4)[i]),unit(expand(t.ptr<float3>(5)[i]))};
    const int source=int(t.ptr<long long>(6)[i]);
    const double* scale=t.ptr<double>(7);
    double distance=scale[1];
    int face=hit(t,r,source,distance,true);
    bool escaped=face<0;
    if(!escaped){
        double left=scale[1]-distance;
        Ray next=bounce(t.ptr<float3>(3)+3*face,r,distance,scale[0]);
        escaped=left<=0. || (norm(next.d)>=1.e-15 && hit(t,next,face,left,false)<0);
    }
    t.ptr<int>(8)[i]=escaped?1:0;
}
