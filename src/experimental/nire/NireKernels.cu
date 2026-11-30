#include "NireKernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace nire {
namespace {

template <typename T> __device__ inline T FromFloat(float v);
template <> __device__ inline float FromFloat<float>(float v) { return v; }
template <> __device__ inline __half FromFloat<__half>(float v) { return __float2half_rn(v); }
__device__ inline float ToFloat(float v) { return v; }
__device__ inline float ToFloat(__half v) { return __half2float(v); }

__device__ inline unsigned char Quantize(float v) {
    return static_cast<unsigned char>(__float2int_rn(__saturatef(v) * 255.0f));
}

template <typename T>
__global__ void PackKernel(cudaSurfaceObject_t src, int srcW, int srcH, int x0, int y0, int w, int h, T* dst,
                           Conventions c) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    // Padding repeats the last row/column, which conv models handle far better than black.
    const int sx = min(max(x0 + x, 0), srcW - 1);
    const int sy = min(max(y0 + y, 0), srcH - 1);
    const uchar4 p = surf2Dread<uchar4>(src, sx * 4, sy); // BGRA in memory
    constexpr float k = 1.0f / 255.0f;
    const float r = p.z * k, g = p.y * k, b = p.x * k;
    const size_t plane = static_cast<size_t>(w) * h;
    const size_t i = static_cast<size_t>(y) * w + x;
    dst[i] = FromFloat<T>((c.bgr ? b : r) * c.scale + c.bias);
    dst[plane + i] = FromFloat<T>(g * c.scale + c.bias);
    dst[2 * plane + i] = FromFloat<T>((c.bgr ? r : b) * c.scale + c.bias);
}

// Tensor channel c of pixel (x, y); planar layout.
template <typename T>
struct Fetch {
    const T* src;
    int width;
    size_t plane;
    __device__ float operator()(int x, int y, int c) const {
        return ToFloat(src[plane * c + static_cast<size_t>(y) * width + x]);
    }
};

__device__ inline void Write(cudaSurfaceObject_t dst, int x, int y, const float t[3], Conventions c) {
    const float r = (c.bgr ? t[2] : t[0]) * c.scale + c.bias;
    const float g = t[1] * c.scale + c.bias;
    const float b = (c.bgr ? t[0] : t[2]) * c.scale + c.bias;
    surf2Dwrite(make_uchar4(Quantize(b), Quantize(g), Quantize(r), 255), dst, x * 4, y, cudaBoundaryModeTrap);
}

// Native size == destination size: plain copy of the kept region.
template <typename T>
__global__ void CopyKernel(const T* src, UnpackMap m, cudaSurfaceObject_t dst, Conventions c) {
    const int dx = m.dstX0 + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int dy = m.dstY0 + static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= m.dstX1 || dy >= m.dstY1) return;
    const Fetch<T> f{src, m.tensorW, static_cast<size_t>(m.tensorW) * m.tensorH};
    const int tx = dx - m.originX, ty = dy - m.originY;
    const float t[3] = {f(tx, ty, 0), f(tx, ty, 1), f(tx, ty, 2)};
    Write(dst, dx, dy, t, c);
}

// Native size != destination size: filtered (see NireResample.h).
template <typename T>
__global__ void ResampleKernel(const T* src, UnpackMap m, float rx, float ry, cudaSurfaceObject_t dst, Conventions c) {
    const int dx = m.dstX0 + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int dy = m.dstY0 + static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (dx >= m.dstX1 || dy >= m.dstY1) return;
    const Fetch<T> f{src, m.tensorW, static_cast<size_t>(m.tensorW) * m.tensorH};
    float t[3];
    ResamplePixel(m, rx, ry, dx, dy, f, t);
    Write(dst, dx, dy, t, c);
}

dim3 Grid(int w, int h, dim3 block) { return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y); }

} // namespace

cudaError_t PackInput(cudaSurfaceObject_t src, int srcW, int srcH, int x0, int y0, int w, int h, void* dst,
                      dvtrt::TensorType type, Conventions c, cudaStream_t stream) {
    if (srcW <= 0 || srcH <= 0 || w <= 0 || h <= 0 || x0 < 0 || y0 < 0 || !dst) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    if (type == dvtrt::TensorType::Float16)
        PackKernel<__half><<<Grid(w, h, block), block, 0, stream>>>(src, srcW, srcH, x0, y0, w, h,
                                                                   static_cast<__half*>(dst), c);
    else
        PackKernel<float><<<Grid(w, h, block), block, 0, stream>>>(src, srcW, srcH, x0, y0, w, h,
                                                                  static_cast<float*>(dst), c);
    return cudaGetLastError();
}

cudaError_t UnpackOutput(const void* src, dvtrt::TensorType type, const UnpackMap& m, Conventions c,
                         cudaSurfaceObject_t dst, cudaStream_t stream) {
    const int w = m.dstX1 - m.dstX0, h = m.dstY1 - m.dstY0;
    if (!src || m.tensorW <= 0 || m.tensorH <= 0 || m.nativeW <= 0 || m.nativeH <= 0 || m.destW <= 0 ||
        m.destH <= 0 || m.dstX0 < 0 || m.dstY0 < 0 || m.dstX1 > m.destW || m.dstY1 > m.destH)
        return cudaErrorInvalidValue;
    if (w <= 0 || h <= 0) return cudaSuccess; // this tile keeps no destination pixels
    const dim3 block(32, 8);
    if (m.nativeW == m.destW && m.nativeH == m.destH) {
        // 1:1: the kept region must lie inside the tensor.
        if (m.dstX0 < m.originX || m.dstY0 < m.originY || m.dstX1 > m.originX + m.tensorW ||
            m.dstY1 > m.originY + m.tensorH)
            return cudaErrorInvalidValue;
        if (type == dvtrt::TensorType::Float16)
            CopyKernel<__half><<<Grid(w, h, block), block, 0, stream>>>(static_cast<const __half*>(src), m, dst, c);
        else
            CopyKernel<float><<<Grid(w, h, block), block, 0, stream>>>(static_cast<const float*>(src), m, dst, c);
        return cudaGetLastError();
    }
    const float rx = Ratio(m.nativeW, m.destW), ry = Ratio(m.nativeH, m.destH);
    if (rx > 8.0f || ry > 8.0f) return cudaErrorInvalidValue; // far outside any sane use; would be very slow
    if (type == dvtrt::TensorType::Float16)
        ResampleKernel<__half><<<Grid(w, h, block), block, 0, stream>>>(static_cast<const __half*>(src), m, rx, ry, dst, c);
    else
        ResampleKernel<float><<<Grid(w, h, block), block, 0, stream>>>(static_cast<const float*>(src), m, rx, ry, dst, c);
    return cudaGetLastError();
}

} // namespace nire
