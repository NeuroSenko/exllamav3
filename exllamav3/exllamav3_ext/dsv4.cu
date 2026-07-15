#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include "dsv4.cuh"
#include "util.h"
#include "util.cuh"

// DeepSeek-V4's mHC mixers.
//
// The residual stream is hc_mult parallel copies of the hidden state. Every sublayer folds them to
// one vector (pre), runs, and scatters the result back while re-mixing the residual with a
// doubly-stochastic matrix (post). The matrix comes from Sinkhorn-normalizing an hc x hc matrix --
// 4x4, twenty iterations of alternating row and column normalization.
//
// In torch that is around 150 kernels per mixer on a one-token tensor, and a block runs two of
// them per step. Fusing to Triton got it to ~47; this gets it to one. The data is 24 floats of
// mixing weights and hc x hidden_size of residual, so the whole thing is latency, not bandwidth.

#define MAX_HC 8
#define HC_THREADS 256
#define MAX_D_PER_THREAD 32     // hidden_size <= HC_THREADS * MAX_D_PER_THREAD

__device__ inline float block_reduce_sum(float v, float* scratch)
{
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < HC_THREADS / 32) v = scratch[threadIdx.x];
    else v = 0.0f;
    if (threadIdx.x < 32)
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

// Split the mix vector into the fold weights, the scatter weights and the mixing matrix. Cheap
// enough (an hc x hc matrix, a few thousand flops) that one thread does all of it while the rest
// of the block waits -- splitting it across threads would cost more in barriers than it saves.
//
// hc is a template parameter, and that is the difference between this being fast and being
// pointless: with a runtime hc the compiler cannot unroll the loops, the hc x hc matrix lands in
// local memory instead of registers, and every one of Sinkhorn's ~600 divides pays a round trip
// through it. Templated, the whole normalization stays in registers.
template <int hc>
__device__ inline void hc_split_sinkhorn
(
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int iters,
    float hc_eps,
    float* s_pre,
    float* s_post,
    float* s_comb
)
{
    float s0 = hc_scale[0], s1 = hc_scale[1], s2 = hc_scale[2];
    for (int i = 0; i < hc; ++i)
    {
        s_pre[i] = 1.0f / (1.0f + expf(-(mixes[i] * s0 + hc_base[i]))) + hc_eps;
        s_post[i] = 2.0f / (1.0f + expf(-(mixes[hc + i] * s1 + hc_base[hc + i])));
    }

    float c[hc * hc];
    #pragma unroll
    for (int i = 0; i < hc; ++i)
    {
        float mx = -INFINITY;
        for (int j = 0; j < hc; ++j)
        {
            int k = 2 * hc + i * hc + j;
            float v = mixes[k] * s2 + hc_base[k];
            c[i * hc + j] = v;
            mx = fmaxf(mx, v);
        }
        float sum = 0.0f;
        for (int j = 0; j < hc; ++j)
        {
            c[i * hc + j] = expf(c[i * hc + j] - mx);
            sum += c[i * hc + j];
        }
        for (int j = 0; j < hc; ++j)
            c[i * hc + j] = c[i * hc + j] / sum + hc_eps;
    }

    // Column first, then (iters - 1) rounds of row-then-column. Matching the reference exactly:
    // starting with the row pass instead gives a different fixed point.
    #pragma unroll
    for (int j = 0; j < hc; ++j)
    {
        float s = hc_eps;
        #pragma unroll
        for (int i = 0; i < hc; ++i) s += c[i * hc + j];
        #pragma unroll
        for (int i = 0; i < hc; ++i) c[i * hc + j] /= s;
    }
    for (int it = 0; it < iters - 1; ++it)
    {
        #pragma unroll
        for (int i = 0; i < hc; ++i)
        {
            float s = hc_eps;
            #pragma unroll
            for (int j = 0; j < hc; ++j) s += c[i * hc + j];
            #pragma unroll
            for (int j = 0; j < hc; ++j) c[i * hc + j] /= s;
        }
        #pragma unroll
        for (int j = 0; j < hc; ++j)
        {
            float s = hc_eps;
            #pragma unroll
            for (int i = 0; i < hc; ++i) s += c[i * hc + j];
            #pragma unroll
            for (int i = 0; i < hc; ++i) c[i * hc + j] /= s;
        }
    }

    #pragma unroll
    for (int k = 0; k < hc * hc; ++k) s_comb[k] = c[k];
}

template <int hc>
__global__ __launch_bounds__(HC_THREADS)
void dsv4_hc_pre_kernel
(
    const __nv_bfloat16* __restrict__ x,        // [n, hc, d]
    const float* __restrict__ mixes,            // [n, (2 + hc) * hc]
    const float* __restrict__ hc_scale,         // [3]
    const float* __restrict__ hc_base,          // [(2 + hc) * hc]
    const float* __restrict__ norm_w,           // [d]
    __half* __restrict__ h,                     // [n, d]        out
    float* __restrict__ post_out,               // [n, hc]       out
    float* __restrict__ comb_out,               // [n, hc, hc]   out
    int d,
    int iters,
    float eps,
    float hc_eps
)
{
    int token = blockIdx.x;
    const __nv_bfloat16* xt = x + (size_t) token * hc * d;
    const float* mt = mixes + (size_t) token * (2 + hc) * hc;

    __shared__ float s_pre[hc];
    __shared__ float s_post[hc];
    __shared__ float s_comb[hc * hc];
    __shared__ float s_red[HC_THREADS / 32];

    if (threadIdx.x == 0)
        hc_split_sinkhorn<hc>(mt, hc_scale, hc_base, iters, hc_eps, s_pre, s_post, s_comb);
    __syncthreads();

    for (int k = threadIdx.x; k < hc; k += HC_THREADS)
        post_out[(size_t) token * hc + k] = s_post[k];
    for (int k = threadIdx.x; k < hc * hc; k += HC_THREADS)
        comb_out[(size_t) token * hc * hc + k] = s_comb[k];

    // Fold, rounding back to bf16: the residual is bf16 and the reference norms the *rounded* fold.
    // Keeping the fp32 sum would be more accurate but is a different function, and mHC compounds
    // the difference layer over layer.
    float yv[MAX_D_PER_THREAD];
    float ssq = 0.0f;
    int nv = 0;
    for (int dd = threadIdx.x; dd < d; dd += HC_THREADS, ++nv)
    {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < hc; ++i)
            acc += s_pre[i] * __bfloat162float(xt[i * d + dd]);
        float y = __bfloat162float(__float2bfloat16(acc));
        yv[nv] = y;
        ssq += y * y;
    }

    float r = rsqrtf(block_reduce_sum(ssq, s_red) / (float) d + eps);

    nv = 0;
    for (int dd = threadIdx.x; dd < d; dd += HC_THREADS, ++nv)
    {
        float v = norm_w[dd] * (yv[nv] * r);
        h[(size_t) token * d + dd] = __float2half(__bfloat162float(__float2bfloat16(v)));
    }
}

// The sublayer output arrives as fp16 from attention and fp32 from the MoE.
template <int hc, bool x_fp32>
__global__ __launch_bounds__(HC_THREADS)
void dsv4_hc_post_kernel
(
    const void* __restrict__ x,                 // [n, d]        sublayer output, fp16 or fp32
    const __nv_bfloat16* __restrict__ residual, // [n, hc, d]
    const float* __restrict__ post,             // [n, hc]
    const float* __restrict__ comb,             // [n, hc, hc]
    __nv_bfloat16* __restrict__ out,            // [n, hc, d]    out
    int d
)
{
    int token = blockIdx.y;
    const __nv_bfloat16* rt = residual + (size_t) token * hc * d;
    __nv_bfloat16* ot = out + (size_t) token * hc * d;

    __shared__ float s_post[hc];
    __shared__ float s_comb[hc * hc];
    for (int k = threadIdx.x; k < hc; k += HC_THREADS)
        s_post[k] = post[(size_t) token * hc + k];
    for (int k = threadIdx.x; k < hc * hc; k += HC_THREADS)
        s_comb[k] = comb[(size_t) token * hc * hc + k];
    __syncthreads();

    int dd = blockIdx.x * HC_THREADS + threadIdx.x;
    if (dd >= d) return;

    float xv = x_fp32 ? ((const float*) x)[(size_t) token * d + dd]
                      : __half2float(((const __half*) x)[(size_t) token * d + dd]);
    float rv[hc];
    #pragma unroll
    for (int i = 0; i < hc; ++i)
        rv[i] = __bfloat162float(rt[i * d + dd]);

    #pragma unroll
    for (int j = 0; j < hc; ++j)
    {
        float acc = s_post[j] * xv;
        #pragma unroll
        for (int i = 0; i < hc; ++i)
            acc += s_comb[i * hc + j] * rv[i];
        ot[j * d + dd] = __float2bfloat16(acc);
    }
}

void dsv4_hc_pre
(
    const at::Tensor& x,
    const at::Tensor& mixes,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const at::Tensor& norm_w,
    at::Tensor& h,
    at::Tensor& post,
    at::Tensor& comb,
    int iters,
    double eps,
    double hc_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kBFloat16);
    TORCH_CHECK_DTYPE(mixes, kFloat);
    TORCH_CHECK_DTYPE(h, kHalf);
    TORCH_CHECK_DIM(x, 3);

    int n = x.size(0);
    int hc = x.size(1);
    int d = x.size(2);
    TORCH_CHECK(d <= HC_THREADS * MAX_D_PER_THREAD, "hidden_size too large");

    #define __(HC) dsv4_hc_pre_kernel<HC><<<n, HC_THREADS, 0, stream>>> \
    ( \
        (const __nv_bfloat16*) x.data_ptr(), \
        (const float*) mixes.data_ptr(), \
        (const float*) hc_scale.data_ptr(), \
        (const float*) hc_base.data_ptr(), \
        (const float*) norm_w.data_ptr(), \
        (__half*) h.data_ptr(), \
        (float*) post.data_ptr(), \
        (float*) comb.data_ptr(), \
        d, iters, (float) eps, (float) hc_eps \
    ); break;

    switch (hc)
    {
        case 2: __(2)
        case 4: __(4)
        case 8: __(8)
        default: TORCH_CHECK(false, "unsupported hc_mult");
    }
    #undef __
    cuda_check(cudaPeekAtLastError());
}

void dsv4_hc_post
(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post,
    const at::Tensor& comb,
    at::Tensor& out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(residual, kBFloat16);
    TORCH_CHECK_DIM(residual, 3);
    bool x_fp32 = x.dtype() == at::kFloat;
    if (!x_fp32) TORCH_CHECK_DTYPE(x, kHalf);

    int n = residual.size(0);
    int hc = residual.size(1);
    int d = residual.size(2);

    dim3 blocks(CEIL_DIVIDE(d, HC_THREADS), n);
    #define __(HC) \
    if (x_fp32) dsv4_hc_post_kernel<HC, true><<<blocks, HC_THREADS, 0, stream>>> \
    ( \
        x.data_ptr(), \
        (const __nv_bfloat16*) residual.data_ptr(), \
        (const float*) post.data_ptr(), \
        (const float*) comb.data_ptr(), \
        (__nv_bfloat16*) out.data_ptr(), \
        d \
    ); \
    else dsv4_hc_post_kernel<HC, false><<<blocks, HC_THREADS, 0, stream>>> \
    ( \
        x.data_ptr(), \
        (const __nv_bfloat16*) residual.data_ptr(), \
        (const float*) post.data_ptr(), \
        (const float*) comb.data_ptr(), \
        (__nv_bfloat16*) out.data_ptr(), \
        d \
    ); break;

    switch (hc)
    {
        case 2: __(2)
        case 4: __(4)
        case 8: __(8)
        default: TORCH_CHECK(false, "unsupported hc_mult");
    }
    #undef __
    cuda_check(cudaPeekAtLastError());
}
