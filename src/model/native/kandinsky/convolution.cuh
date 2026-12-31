// SPDX-License-Identifier: MPL-2.0
// One warp computes a 32 x 32 output tile. Traverse all 27 spatial
// offsets in the learned weight order without constructing im2col.
// The input has one leading zero row for an absent neighbor.
namespace mesh_convolution {
using Pair=unsigned;
__device__ __forceinline__ void multiply(float (&sum)[4], Pair a0, Pair a1,
                                         Pair a2, Pair a3, Pair b0, Pair b1){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
}
extern "C" __global__ void mesh_sparse_conv(mesh_field::Task t) {
    using namespace mesh_convolution;
    const int width=t.side, stride=width/2;
    const int lane=threadIdx.x&31;
    const int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int row=warp/(width/32)*32;
    if(row>=t.length)return;
    const int out=warp%(width/32)*32;
    const int group=lane/4,col=lane%4;
    auto features=t.ptr<Pair>(0);
    auto neighbors=t.ptr<int>(1);
    auto weights=t.ptr<Pair>(2);
    float acc[2][4][4]={};
    #pragma unroll 1
    for(int tap=0;tap<27;tap++){
        const int input=row+lane<t.length?neighbors[(row+lane)*27+tap]:0;
        if(!__any_sync(0xffffffff,input!=0))continue;
        const int valid=unsigned(input)<=t.points?input:0;
        const Pair* base[4];
        const Pair* kernel[4];
        #pragma unroll
        for(int j=0;j<4;j++){
            const int neighbor=__shfl_sync(0xffffffff,valid,group+8*j);
            base[j]=features+size_t(neighbor)*stride+col;
            kernel[j]=weights+((out+group+8*j)*27+tap)*stride+col;
        }
        #pragma unroll 2
        for(int offset=0;offset<stride;offset+=8){
            Pair left[4][2],right[4][2];
            #pragma unroll
            for(int j=0;j<4;j++){
                left[j][0]=base[j][offset];
                left[j][1]=base[j][offset+4];
                right[j][0]=kernel[j][offset];
                right[j][1]=kernel[j][offset+4];
            }
            #pragma unroll
            for(int a=0;a<2;a++){
                #pragma unroll
                for(int b=0;b<4;b++)
                    multiply(acc[a][b],left[2*a][0],left[2*a+1][0],
                            left[2*a][1],left[2*a+1][1],right[b][0],right[b][1]);
            }
        }
    }
    #pragma unroll
    for(int b=0;b<4;b++){
        const int channel=out/2+4*b+col;
        const auto bias=t.ptr<__half2>(3)[channel];
        #pragma unroll
        for(int a=0;a<4;a++){
            const int dst=row+group+8*a;
            const float* value=acc[a/2][b]+2*(a&1);
            if(dst<t.length)t.ptr<__half2>(4)[dst*stride+channel]=
                __hadd2(__floats2half2_rn(value[0],value[1]),bias);
        }
    }
}
