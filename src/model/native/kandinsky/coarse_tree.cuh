// SPDX-License-Identifier: MPL-2.0
// The 512-grid decoder uses a Morton BVH and a bounded max heap.
// Unlike the 1024-grid stencil, equal distances at rank 32 depend on
// both the search order and which earlier maxima were replaced.
namespace mesh_coarse {
using mesh_field::Task;
__device__ __forceinline__ int square(int n) {return n*n;}
__device__ __forceinline__ int radius2(int3 query,int code){
    int3 p=mesh_field::unpack(code,512);
    return square(2*p.x+1-query.x)+square(2*p.y+1-query.y)+square(2*p.z+1-query.z);
}
__device__ __forceinline__ int gap(int q,int lo,int hi){
    return max(0,max(2*lo+1-q,q-2*hi-1));
}
__device__ __forceinline__ int bound(int3 q,int4 node){
    auto a=mesh_field::unpack(node.z,512);
    auto b=mesh_field::unpack(node.w,512);
    return square(gap(q.x,a.x,b.x))+square(gap(q.y,a.y,b.y))+square(gap(q.z,a.z,b.z));
}
// A candidate stores an integer distance (strictly below 27) in its
// high byte and a point ID in its low 24 bits. Comparisons ignore IDs.
__device__ __forceinline__ void insert(int* heap,int& count,int score,int id){
    const int entry=(score<<24)|id;
    if(count<32){
        int slot=count++;
        while(slot>0){
            int up=(slot-1)/2;
            if((heap[up]>>24)>=score)break;
            heap[slot]=heap[up];
            slot=up;
        }
        heap[slot]=entry;
    } else if(score<(heap[0]>>24)){
        int slot=0;
        while(2*slot+1<32){
            int next=slot*2+1;
            if(next<31 && (heap[next+1]>>24)>(heap[next]>>24))++next;
            if((heap[next]>>24)<=score)break;
            heap[slot]=heap[next];
            slot=next;
        }
        heap[slot]=entry;
    }
}

__device__ __forceinline__ int find(Task t,int3 q,int lane,int* heap,int& count){
    const auto* nodes=t.ptr<int4>(1);
    const auto* order=t.ptr<int>(2);
    const auto* points=t.ptr<int>(4);
    const unsigned full=0xffffffffu;
    int pending=0, size=1, limit=27;
    count=0;
    while(size){
        --size;
        const int index=__shfl_sync(full,pending,size);
        const int4 node=nodes[index];
        if(index>=65535 || node.y-node.x<=1){
            for(int start=node.x;start<node.y;start+=32){
                const int pos=start+lane;
                int id=pos<node.y?order[pos]:-1;
                int d=unsigned(id)<t.points?radius2(q,points[id]):27;
                unsigned good=__ballot_sync(full,d<limit);
                while(good){
                    const int from=__ffs(good)-1;
                    const int key=__shfl_sync(full,id,from);
                    const int score=__shfl_sync(full,d,from);
                    if(lane==0)insert(heap,count,score,key);
                    good&=good-1;
                }
                if(lane==0 && count==32)limit=heap[0]>>24;
                limit=__shfl_sync(full,limit,0);
            }
        }else{
            const int left=index*2+1;
            const int dist=lane<2?bound(q,nodes[left+lane]):27;
            const int low=__shfl_sync(full,dist,0),high=__shfl_sync(full,dist,1);
            // Right is visited first on equal distance. One lane holds
            // one deferred node, at most 17 entries for the depth bound.
            if(min(low,high)<limit){
                const int near_idx=low<high?left:left+1;
                const bool both=max(low,high)<limit;
                if(lane==size)pending=both?(low<high?left+1:left):near_idx;
                if(both && lane==size+1)pending=near_idx;
                size+=both?2:1;
            }
        }
    }
    __syncwarp();
    count=__shfl_sync(full,count,0);
    return lane<count?(heap[lane]&0x00ffffff):-1;
}
}
