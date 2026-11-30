#pragma once
// GPU-side packing between D3D11 textures (seen by CUDA as surfaces) and the
// planar NCHW tensors TensorRT engines use. Everything runs on the caller's
// stream; nothing is copied to the CPU.

#include <cuda_runtime_api.h>

namespace dvtrt {

enum class TensorType { Float32, Float16 };

struct Rect { int x = 0, y = 0, w = 0, h = 0; };

// Reads `region` of a BGRA8 (DXGI_FORMAT_B8G8R8A8_UNORM) surface and writes it
// as RGB in [0,1] into channels [channelOffset, channelOffset+3) of a planar
// tensor shaped [totalChannels, region.h, region.w] (batch 1).
// Use channelOffset/totalChannels to pack several frames into one input.
cudaError_t PackBgra8ToNchw(cudaSurfaceObject_t src, Rect region, void* dst, TensorType type,
                            int channelOffset, int totalChannels, cudaStream_t stream);

// Takes `crop` (in tensor pixel coordinates) from an RGB planar tensor shaped
// [>=3, tensorH, tensorW], clamps to [0,1], and writes it to a BGRA8 surface
// with its top-left corner at (dstX, dstY). Alpha is written as 1.
cudaError_t UnpackNchwToBgra8(const void* src, TensorType type, int tensorW, int tensorH, Rect crop,
                              cudaSurfaceObject_t dst, int dstX, int dstY, cudaStream_t stream);

} // namespace dvtrt
