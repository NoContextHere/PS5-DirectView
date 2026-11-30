#include "ImageKernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace dvtrt {
namespace {

template <typename T> __device__ inline T FromFloat(float v);
template <> __device__ inline float FromFloat<float>(float v) { return v; }
template <> __device__ inline __half FromFloat<__half>(float v) { return __float2half_rn(v); }
__device__ inline float ToFloat(float v) { return v; }
__device__ inline float ToFloat(__half v) { return __half2float(v); }

template <typename T>
__global__ void PackKernel(cudaSurfaceObject_t src, Rect r, T* dst, int c0) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= r.w || y >= r.h) return;
    const uchar4 p = surf2Dread<uchar4>(src, (r.x + x) * 4, r.y + y, cudaBoundaryModeClamp);
    const size_t plane = static_cast<size_t>(r.w) * r.h;
    const size_t i = static_cast<size_t>(y) * r.w + x;
    constexpr float k = 1.0f / 255.0f;
    T* base = dst + plane * c0;
    base[i] = FromFloat<T>(p.z * k);              // R  (BGRA in memory)
    base[plane + i] = FromFloat<T>(p.y * k);      // G
    base[2 * plane + i] = FromFloat<T>(p.x * k);  // B
}

template <typename T>
__global__ void UnpackKernel(const T* src, int tw, int th, Rect crop, cudaSurfaceObject_t dst, int dx, int dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= crop.w || y >= crop.h) return;
    const size_t plane = static_cast<size_t>(tw) * th;
    const size_t i = static_cast<size_t>(crop.y + y) * tw + (crop.x + x);
    auto q = [](float v) { return static_cast<unsigned char>(__float2int_rn(__saturatef(v) * 255.0f)); };
    const uchar4 p = make_uchar4(q(ToFloat(src[2 * plane + i])), q(ToFloat(src[plane + i])), q(ToFloat(src[i])), 255);
    surf2Dwrite(p, dst, (dx + x) * 4, dy + y, cudaBoundaryModeTrap);
}

dim3 Grid(int w, int h, dim3 block) { return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y); }

} // namespace

cudaError_t PackBgra8ToNchw(cudaSurfaceObject_t src, Rect r, void* dst, TensorType type,
                            int channelOffset, int totalChannels, cudaStream_t stream) {
    if (r.w <= 0 || r.h <= 0 || channelOffset < 0 || channelOffset + 3 > totalChannels) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    if (type == TensorType::Float16)
        PackKernel<__half><<<Grid(r.w, r.h, block), block, 0, stream>>>(src, r, static_cast<__half*>(dst), channelOffset);
    else
        PackKernel<float><<<Grid(r.w, r.h, block), block, 0, stream>>>(src, r, static_cast<float*>(dst), channelOffset);
    return cudaGetLastError();
}

cudaError_t UnpackNchwToBgra8(const void* src, TensorType type, int tw, int th, Rect crop,
                              cudaSurfaceObject_t dst, int dx, int dy, cudaStream_t stream) {
    if (crop.w <= 0 || crop.h <= 0 || crop.x < 0 || crop.y < 0 || crop.x + crop.w > tw || crop.y + crop.h > th)
        return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    if (type == TensorType::Float16)
        UnpackKernel<__half><<<Grid(crop.w, crop.h, block), block, 0, stream>>>(static_cast<const __half*>(src), tw, th, crop, dst, dx, dy);
    else
        UnpackKernel<float><<<Grid(crop.w, crop.h, block), block, 0, stream>>>(static_cast<const float*>(src), tw, th, crop, dst, dx, dy);
    return cudaGetLastError();
}

} // namespace dvtrt
