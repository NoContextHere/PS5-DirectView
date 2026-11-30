#pragma once
#include <cuda_runtime_api.h>
#include <surface_types.h>

// RIFE-specific kernels (RifeKernels.cu); output conversion uses the shared
// dvtrt::UnpackNchwToBgra8. All asynchronous on `stream`. Surfaces are BGRA8
// (DXGI_FORMAT_B8G8R8A8_UNORM) textures mapped from D3D11.
extern "C" {
// Pack two w x h frames into [1,3,ph,pw] RGB tensors (edge replicated),
// FP16 when `half` is nonzero, otherwise FP32.
cudaError_t RifePackPair(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                         void* outA, void* outB, int half, int pw, int ph, cudaStream_t stream);
// Sum of |luma(a) - luma(b)| on an 8x8 sample grid; divide by the sample
// count ((w+7)/8 * (h+7)/8) for the mean (0..255).
cudaError_t RifeSceneDiff(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                          unsigned long long* deviceSum, cudaStream_t stream);
}
