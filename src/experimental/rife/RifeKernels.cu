// CUDA pre- and post-processing for RIFE frame generation. The D3D11
// textures are mapped into CUDA as BGRA8 arrays (no copies through system
// memory); these kernels read and write them through surface objects.
#include "RifeKernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ float3 LoadRgb(cudaSurfaceObject_t s, int x, int y) {
    const uchar4 p = surf2Dread<uchar4>(s, x * 4, y); // memory order B,G,R,A
    return make_float3(p.z * (1.0f / 255.0f), p.y * (1.0f / 255.0f), p.x * (1.0f / 255.0f));
}

template <typename T> __device__ __forceinline__ T Cvt(float v);
__device__ __forceinline__ float ToF(float v) { return v; }
__device__ __forceinline__ float ToF(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float Cvt<float>(float v) { return v; }
template <> __device__ __forceinline__ __half Cvt<__half>(float v) { return __float2half_rn(v); }

// Two frames in one launch: tensor layout [1,3,ph,pw] RGB, edge-replicated
// beyond the capture size so RIFE never sees a black border as motion.
// (dvtrt::PackBgra8ToNchw has no padding, and RIFE needs sizes that are a
// multiple of 64 or 128, e.g. 1440 rows -> 1472.)
template <typename T>
__global__ void PackPair(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                         T* outA, T* outB, int pw, int ph) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= pw || y >= ph) return;
    const int sx = min(x, w - 1), sy = min(y, h - 1);
    const size_t plane = static_cast<size_t>(pw) * ph;
    const size_t i = static_cast<size_t>(y) * pw + x;
    const float3 ca = LoadRgb(a, sx, sy);
    const float3 cb = LoadRgb(b, sx, sy);
    outA[i] = Cvt<T>(ca.x); outA[i + plane] = Cvt<T>(ca.y); outA[i + 2 * plane] = Cvt<T>(ca.z);
    outB[i] = Cvt<T>(cb.x); outB[i + plane] = Cvt<T>(cb.y); outB[i + 2 * plane] = Cvt<T>(cb.z);
}

// Mean absolute luma difference on an 8x8-pixel sample grid, accumulated as
// an integer sum (0..255 per sample) so the result is deterministic.
__global__ void SceneDiff(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                          unsigned long long* sum) {
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int y = (blockIdx.y * blockDim.y + threadIdx.y) * 8;
    unsigned int d = 0;
    if (x < w && y < h) {
        const uchar4 pa = surf2Dread<uchar4>(a, x * 4, y);
        const uchar4 pb = surf2Dread<uchar4>(b, x * 4, y);
        const int la = (pa.z * 54 + pa.y * 183 + pa.x * 19) >> 8; // BT.709 luma
        const int lb = (pb.z * 54 + pb.y * 183 + pb.x * 19) >> 8;
        d = static_cast<unsigned int>(abs(la - lb));
    }
    // Block is 32 wide, so each row of the block is one full warp.
    for (int o = 16; o > 0; o >>= 1) d += __shfl_down_sync(0xffffffffu, d, o);
    if (threadIdx.x == 0 && d) atomicAdd(sum, static_cast<unsigned long long>(d));
}

__device__ __forceinline__ int MaxChannelDiff(uchar4 p, uchar4 q) {
    return max(max(abs(p.x - q.x), abs(p.y - q.y)), abs(p.z - q.z));
}

// Generated frame -> BGRA8, optionally keeping still pixels from the real
// frames (see RifeUnpackMid in RifeKernels.h).
template <typename T>
__global__ void UnpackMid(const T* mid, int pw, int ph, cudaSurfaceObject_t a, cudaSurfaceObject_t b,
                          cudaSurfaceObject_t out, int w, int h, int protect, float lo, float invRange) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const size_t plane = static_cast<size_t>(pw) * ph;
    const size_t i = static_cast<size_t>(y) * pw + x;
    float r = __saturatef(ToF(mid[i])), g = __saturatef(ToF(mid[i + plane])), bl = __saturatef(ToF(mid[i + 2 * plane]));
    if (protect) {
        int still = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            const int sy = min(max(y + dy, 0), h - 1);
            for (int dx = -1; dx <= 1; ++dx) {
                const int sx = min(max(x + dx, 0), w - 1);
                still = max(still, MaxChannelDiff(surf2Dread<uchar4>(a, sx * 4, sy), surf2Dread<uchar4>(b, sx * 4, sy)));
            }
        }
        const float moving = __saturatef((static_cast<float>(still) - lo) * invRange);
        if (moving < 1.0f) {
            const uchar4 pa = surf2Dread<uchar4>(a, x * 4, y);
            const uchar4 pb = surf2Dread<uchar4>(b, x * 4, y);
            constexpr float k = 0.5f / 255.0f; // average of the two real frames
            r = (pa.z + pb.z) * k + moving * (r - (pa.z + pb.z) * k);
            g = (pa.y + pb.y) * k + moving * (g - (pa.y + pb.y) * k);
            bl = (pa.x + pb.x) * k + moving * (bl - (pa.x + pb.x) * k);
        }
    }
    auto q = [](float v) { return static_cast<unsigned char>(__float2int_rn(__saturatef(v) * 255.0f)); };
    surf2Dwrite(make_uchar4(q(bl), q(g), q(r), 255), out, x * 4, y);
}

} // namespace

extern "C" {

cudaError_t RifePackPair(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                         void* outA, void* outB, int half, int pw, int ph, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((pw + block.x - 1) / block.x, (ph + block.y - 1) / block.y);
    if (half)
        PackPair<__half><<<grid, block, 0, stream>>>(a, b, w, h, static_cast<__half*>(outA),
                                                     static_cast<__half*>(outB), pw, ph);
    else
        PackPair<float><<<grid, block, 0, stream>>>(a, b, w, h, static_cast<float*>(outA),
                                                    static_cast<float*>(outB), pw, ph);
    return cudaGetLastError();
}

cudaError_t RifeSceneDiff(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                          unsigned long long* deviceSum, cudaStream_t stream) {
    cudaError_t e = cudaMemsetAsync(deviceSum, 0, sizeof(unsigned long long), stream);
    if (e != cudaSuccess) return e;
    const dim3 block(32, 8);
    const int sw = (w + 7) / 8, sh = (h + 7) / 8;
    const dim3 grid((sw + block.x - 1) / block.x, (sh + block.y - 1) / block.y);
    SceneDiff<<<grid, block, 0, stream>>>(a, b, w, h, deviceSum);
    return cudaGetLastError();
}

cudaError_t RifeUnpackMid(const void* mid, int half, int pw, int ph, cudaSurfaceObject_t a, cudaSurfaceObject_t b,
                          cudaSurfaceObject_t out, int w, int h, int protect, float lo, float hi,
                          cudaStream_t stream) {
    if (w <= 0 || h <= 0 || w > pw || h > ph) return cudaErrorInvalidValue;
    const float invRange = 1.0f / fmaxf(hi - lo, 1.0f);
    const dim3 block(32, 8);
    const dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    if (half)
        UnpackMid<__half><<<grid, block, 0, stream>>>(static_cast<const __half*>(mid), pw, ph, a, b, out, w, h,
                                                      protect, lo, invRange);
    else
        UnpackMid<float><<<grid, block, 0, stream>>>(static_cast<const float*>(mid), pw, ph, a, b, out, w, h,
                                                     protect, lo, invRange);
    return cudaGetLastError();
}

} // extern "C"
