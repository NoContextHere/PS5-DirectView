#pragma once
#include <cuda_runtime_api.h>
#include <surface_types.h>

// RIFE-specific kernels (RifeKernels.cu). All asynchronous on `stream`.
// Surfaces are BGRA8 (DXGI_FORMAT_B8G8R8A8_UNORM) textures mapped from D3D11.
extern "C" {
// Pack two w x h frames into [1,3,ph,pw] RGB tensors (edge replicated),
// FP16 when `half` is nonzero, otherwise FP32.
cudaError_t RifePackPair(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                         void* outA, void* outB, int half, int pw, int ph, cudaStream_t stream);
// Sum of |luma(a) - luma(b)| on an 8x8 sample grid; divide by the sample
// count ((w+7)/8 * (h+7)/8) for the mean (0..255).
cudaError_t RifeSceneDiff(cudaSurfaceObject_t a, cudaSurfaceObject_t b, int w, int h,
                          unsigned long long* deviceSum, cudaStream_t stream);
// Writes the generated frame (planar RGB tensor [3,ph,pw], FP16 when `half`
// is nonzero, else FP32) into the w x h BGRA8 surface `out`.
// With `protect` nonzero, pixels whose 3x3 neighbourhood is unchanged
// between the two real frames a and b (HUD, subtitles, crosshair, static
// overlays) keep the real frames' value instead of RIFE's estimate, which
// stops still text from wobbling or ghosting when the scene behind it
// moves. `lo`..`hi` is the ramp on the largest channel difference (0..255):
// at or below lo the pixel is treated as still, at or above hi as moving.
cudaError_t RifeUnpackMid(const void* mid, int half, int pw, int ph, cudaSurfaceObject_t a, cudaSurfaceObject_t b,
                          cudaSurfaceObject_t out, int w, int h, int protect, float lo, float hi,
                          cudaStream_t stream);
}
